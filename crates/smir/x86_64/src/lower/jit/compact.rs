//! Compact forms for the blocks of a region that execute once per entry.
//!
//! A memory access in such a block computes its address and calls the TLB probe
//! of the region instead of containing one. A block inside a loop keeps the
//! probe inline.

use super::super::{X86_64Lowerer, X86Emitter};
use super::access_helper::AccessHelper;
use super::fast_tlb::{FastTlbAddr, NarrowOffset, host_supports_lahf_lm};
use super::shared::SharedCode;
use super::status_flags::AccessFlags;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_EXIT_PC_OFFSET, X86_GUEST_READ_TLB_OFFSET,
    X86_GUEST_RETIRED_COUNT_OFFSET, X86_GUEST_WRITE_TLB_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::hash::FastHashMap;
use rax_smir::ir::SmirFunction;
use rax_smir::ir::types::{Address, BlockId, DispSize, MemWidth, OpWidth, SignExtend};
use std::collections::HashSet;

/// Call of the shared probe. A refused access finds its entry in the table of
/// the region through the return address.
pub(super) struct CalledAccess {
    return_pos: usize,
    guest_pc: u64,
    /// Completed instructions in front of the access that no code has counted.
    retired: i32,
}

/// Bytes of a table entry: the return address relative to the table, the guest
/// PC relative to the one of the first entry, and the pending count.
const ENTRY_SIZE: u8 = 12;

/// Offsets of the guest RSI and RDI from the stack pointer of an access.
const SAVED_RSI: i32 = 8;
const SAVED_RDI: i32 = 0;

/// Destination of a load, or source of a store.
#[derive(Clone, Copy)]
pub(super) enum AccessValue {
    Register(u8),
    Immediate(i64),
    /// Stack word at this offset from the stack pointer inside the frame of a
    /// helper call, which is as large as the one of a called access.
    Stack(i32),
}

/// Scalar access that a called probe can perform.
pub(super) struct ScalarAccess<'a> {
    pub(super) guest_pc: u64,
    pub(super) is_load: bool,
    pub(super) value: AccessValue,
    pub(super) addr: &'a Address,
    pub(super) mem_width: MemWidth,
    pub(super) sign: SignExtend,
    pub(super) size: i32,
    pub(super) linear_offset: i32,
    pub(super) zero_extend_stack_store: bool,
}

impl X86_64Lowerer {
    /// Use the compact forms in blocks outside of loops.
    pub fn set_compact_code(&mut self, on: bool) {
        self.compact_code = on;
    }

    /// Blocks of `func` that can execute more than once per entry. Everything
    /// without the compact forms.
    pub(in super::super) fn repeated_blocks(
        &self,
        func: &SmirFunction,
    ) -> Option<HashSet<BlockId>> {
        (self.compact_code && self.shared_code.is_some()).then(|| blocks_in_cycles(func))
    }

    /// Perform a scalar access through the called probe. Returns false without
    /// code if the access needs another form.
    pub(super) fn try_emit_called_access(
        &mut self,
        access: ScalarAccess<'_>,
    ) -> Result<bool, LowerError> {
        if !self.compact_block || !self.can_call_probe(access.guest_pc) {
            return Ok(false);
        }
        let Some(address) = self.classify_fast_tlb_addr(access.addr) else {
            return Ok(false);
        };
        if !has_short_displacement(&address) {
            return Ok(false);
        }

        let (rsi, rdi) = (PhysReg::Rsi, PhysReg::Rdi);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_push(rsi);
        emitter.emit_push(rdi);
        let rdi_changed = self.emit_called_access_address(&address, access.linear_offset);
        let size = access.size as u8;
        let helper = if access.is_load {
            AccessHelper::Load {
                size,
                signed: access.sign == SignExtend::Sign,
            }
        } else {
            self.emit_called_store_value(&access, rdi_changed);
            AccessHelper::Store { size }
        };
        self.emit_called_probe(helper, access.guest_pc);
        if access.is_load {
            self.emit_called_load_result(&access);
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(rdi);
        emitter.emit_pop(rsi);
        Ok(true)
    }

    /// Whether the instruction at `guest_pc` can use
    /// [`Self::emit_called_probe`]. The table of the sites has 32 bits for its
    /// distance from the first one.
    pub(super) fn can_call_probe(&self, guest_pc: u64) -> bool {
        self.shared_code.as_ref().is_some_and(|shared| {
            let first = shared.accesses.first();
            first.is_none_or(|first| {
                i32::try_from(guest_pc.wrapping_sub(first.guest_pc) as i64).is_ok()
            })
        })
    }

    /// Call the probe of the region for the access of the instruction at
    /// `guest_pc` to the linear address in RSI. RDI is the value of a store and
    /// receives that of a load. The guest RSI and RDI are on the stack, in this
    /// order. RSI changes, and the status flags do not. A refused access leaves
    /// the region at the instruction.
    pub(super) fn emit_called_probe(&mut self, helper: AccessHelper, guest_pc: u64) {
        let flags = self.shared_access_flags();
        self.emit_shared_call(SharedCode::CalledAccess { helper, flags });
        let site = CalledAccess {
            return_pos: self.code.position(),
            guest_pc,
            retired: self.unpublished_retirement,
        };
        if let Some(shared) = &mut self.shared_code {
            shared.accesses.push(site);
        }
    }

    /// Compute the linear address to RSI. Every guest register that lives in a
    /// host register is live, and no flag changes. Outside 64-bit mode the
    /// probe discards the upper half. Returns whether RDI has changed.
    fn emit_called_access_address(&mut self, address: &FastTlbAddr, linear_offset: i32) -> bool {
        let (rsi, rdi) = (PhysReg::Rsi, PhysReg::Rdi);
        let (segment, base, index, displacement, narrow) = match *address {
            FastTlbAddr::Direct(base) => (None, Some(base), None, 0, None),
            FastTlbAddr::BaseOffset(base, offset) => (None, Some(base), None, offset, None),
            FastTlbAddr::BaseIndexScale {
                base,
                index,
                shift,
                disp,
            } => (None, base, Some((index, shift)), disp, None),
            FastTlbAddr::Absolute(address) => (None, None, None, address as i64, None),
            FastTlbAddr::SegmentRel {
                seg_off,
                base,
                index,
                shift,
                disp,
            } => (
                Some(seg_off),
                base,
                index.map(|index| (index, shift)),
                disp,
                None,
            ),
            FastTlbAddr::Narrow {
                seg_off,
                base,
                index,
                disp,
                bits,
            } => (seg_off, base, index, i64::from(disp as i32), Some(bits)),
        };

        let mut rdi_changed = self.emit_called_access_offset(base, index, displacement);
        match narrow {
            Some(NarrowOffset::Bits32) => self.code.emit_bytes(&[0x89, 0xF6]), // mov esi, esi
            Some(NarrowOffset::Bits16) => self.code.emit_bytes(&[0x0F, 0xB7, 0xF6]), // movzx esi, si
            None => {}
        }
        if let Some(segment) = segment {
            self.emit_load_state_ptr_rdi();
            self.emit_struct_mov(rdi, rdi.encoding(), segment, false);
            X86Emitter::new(&mut self.code).emit_lea_sib(rsi, Some(rsi), rdi, 1, 0);
            rdi_changed = true;
        }
        if linear_offset != 0 {
            X86Emitter::new(&mut self.code).emit_lea(rsi, rsi, linear_offset);
        }
        rdi_changed
    }

    /// `RSI = base + (index << shift) + displacement`. The displacement of an
    /// address with a register has 32 bits. Returns whether RDI has changed.
    fn emit_called_access_offset(
        &mut self,
        base: Option<u8>,
        index: Option<(u8, u8)>,
        displacement: i64,
    ) -> bool {
        let (rsi, rdi) = (PhysReg::Rsi, PhysReg::Rdi);
        if base.is_none() && index.is_none() {
            self.emit_movabs(rsi.encoding(), displacement as u64);
            return false;
        }
        let displacement = displacement as i32;
        // A register outside the host registers goes to a free one of RSI and
        // RDI, which the other operand does not use.
        let base_home = base.map(|register| (register, resident(register)));
        let index_home = index.map(|(register, shift)| (register, shift, resident(register)));
        let base_scratch = match index_home {
            Some((_, _, Some(PhysReg::Rsi))) => rdi,
            _ => rsi,
        };
        let index_scratch = match base_home {
            Some((_, Some(PhysReg::Rsi) | None)) => rdi,
            _ => rsi,
        };
        let mut rdi_changed = false;
        let mut load = |lowerer: &mut Self, register: u8, scratch: PhysReg| {
            X86Emitter::new(&mut lowerer.code).emit_mov_rm(
                scratch,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
            lowerer.emit_struct_mov(scratch, scratch.encoding(), i32::from(register) * 8, false);
            rdi_changed |= scratch == rdi;
            scratch
        };
        let base = base_home
            .map(|(register, home)| home.unwrap_or_else(|| load(self, register, base_scratch)));
        let index = index_home.map(|(register, shift, home)| {
            let home = home.unwrap_or_else(|| load(self, register, index_scratch));
            (home, 1u8 << shift)
        });
        let mut emitter = X86Emitter::new(&mut self.code);
        match (base, index) {
            (base, Some((index, scale))) => {
                emitter.emit_lea_sib(rsi, base, index, scale, displacement);
            }
            (Some(base), None) if displacement == 0 => {
                if base != rsi {
                    emitter.emit_mov_rr(rsi, base, OpWidth::W64);
                }
            }
            (Some(base), None) => emitter.emit_lea(rsi, base, displacement),
            (None, None) => unreachable!("the address has a register"),
        }
        rdi_changed
    }

    /// Load the value of a store to RDI. No flag changes.
    fn emit_called_store_value(&mut self, access: &ScalarAccess<'_>, rdi_changed: bool) {
        let rdi = PhysReg::Rdi;
        let mut emitter = X86Emitter::new(&mut self.code);
        match access.value {
            AccessValue::Stack(offset) => {
                let width = access.mem_width.to_op_width().unwrap_or(OpWidth::W64);
                if access.zero_extend_stack_store && width != OpWidth::W64 {
                    emitter.emit_movzx_rm_disp(
                        rdi,
                        PhysReg::Rsp,
                        offset,
                        DispSize::Auto,
                        width,
                        OpWidth::W64,
                    );
                } else {
                    emitter.emit_mov_rm(rdi, PhysReg::Rsp, offset, OpWidth::W64);
                }
            }
            AccessValue::Immediate(value) => self.emit_movabs(rdi.encoding(), value as u64),
            AccessValue::Register(register) => match resident(register) {
                Some(PhysReg::Rsi) => {
                    emitter.emit_mov_rm(rdi, PhysReg::Rsp, SAVED_RSI, OpWidth::W64);
                }
                Some(PhysReg::Rdi) => {
                    if rdi_changed {
                        emitter.emit_mov_rm(rdi, PhysReg::Rsp, SAVED_RDI, OpWidth::W64);
                    }
                }
                Some(source) => emitter.emit_mov_rr(rdi, source, OpWidth::W64),
                None => {
                    self.emit_load_state_ptr_rdi();
                    self.emit_struct_mov(rdi, rdi.encoding(), i32::from(register) * 8, false);
                }
            },
        }
    }

    /// Deliver the value of a load from RDI. No flag changes.
    fn emit_called_load_result(&mut self, access: &ScalarAccess<'_>) {
        let (rsp, rdi) = (PhysReg::Rsp, PhysReg::Rdi);
        // An unsigned load of 1 or 2 bytes keeps the bits above them.
        let width = match (access.mem_width, access.sign) {
            (MemWidth::B1, SignExtend::Zero) => OpWidth::W8,
            (MemWidth::B2, SignExtend::Zero) => OpWidth::W16,
            _ => OpWidth::W64,
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        match access.value {
            AccessValue::Stack(offset) => emitter.emit_mov_mr(rsp, offset, rdi, OpWidth::W64),
            AccessValue::Register(register) => match resident(register) {
                Some(PhysReg::Rsi) => emitter.emit_mov_mr(rsp, SAVED_RSI, rdi, width),
                Some(PhysReg::Rdi) => emitter.emit_mov_mr(rsp, SAVED_RDI, rdi, width),
                Some(destination) => emitter.emit_mov_rr(destination, rdi, width),
                None => {
                    let rsi = PhysReg::Rsi;
                    emitter.emit_mov_rm(rsi, PhysReg::Rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
                    emitter.emit_mov_mr(rsi, i32::from(register) * 8, rdi, width);
                    if register == 5 {
                        // The epilogue returns the word at RBP as guest RBP.
                        emitter.emit_mov_mr(PhysReg::Rbp, 0, rdi, width);
                    }
                }
            },
            AccessValue::Immediate(_) => unreachable!("a load has a destination"),
        }
    }

    /// Body of [`SharedCode::CalledAccess`].
    pub(super) fn emit_called_access_body(&mut self, helper: AccessHelper, flags: AccessFlags) {
        let (rax, rsp, rsi, rdi) = (PhysReg::Rax, PhysReg::Rsp, PhysReg::Rsi, PhysReg::Rdi);
        let (table, size, is_load) = match helper {
            AccessHelper::Load { size, .. } => (X86_GUEST_READ_TLB_OFFSET, size, true),
            AccessHelper::Store { size } => (X86_GUEST_WRITE_TLB_OFFSET, size, false),
            AccessHelper::Vector { .. }
            | AccessHelper::ReadModifyWrite { .. }
            | AccessHelper::CompareExchange { .. } => {
                unreachable!("vector and atomic accesses contain their probe")
            }
        };
        let use_lahf = host_supports_lahf_lm();
        X86Emitter::new(&mut self.code).emit_push(rax);
        self.begin_shared_access_flags(flags);
        self.emit_save_status_flags(use_lahf);
        if !is_load {
            X86Emitter::new(&mut self.code).emit_push(rdi);
        }
        if self.x86_mode32 || self.x86_mode16 {
            self.code.emit_bytes(&[0x89, 0xF6]); // mov esi, esi
        }
        self.emit_load_state_ptr_rax();
        let miss = self.emit_tlb_lookup(table, i32::from(size), 1);

        // RSI is the host address.
        let width = match size {
            1 => OpWidth::W8,
            2 => OpWidth::W16,
            4 => OpWidth::W32,
            _ => OpWidth::W64,
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        match helper {
            AccessHelper::Load { signed: true, .. } if width != OpWidth::W64 => {
                emitter.emit_movsx_rm_disp(rdi, rsi, 0, DispSize::Auto, width, OpWidth::W64);
            }
            AccessHelper::Load { .. } if matches!(width, OpWidth::W8 | OpWidth::W16) => {
                emitter.emit_movzx_rm_disp(rdi, rsi, 0, DispSize::Auto, width, OpWidth::W32);
            }
            AccessHelper::Load { .. } => emitter.emit_mov_rm(rdi, rsi, 0, width),
            _ => {
                emitter.emit_pop(rdi);
                emitter.emit_mov_mr(rsi, 0, rdi, width);
            }
        }
        let release = self.code.position();
        self.emit_release_status_flags(use_lahf);
        self.begin_unparked_code();
        X86Emitter::new(&mut self.code).emit_pop(rax);
        self.code.emit_u8(0xC3); // ret

        self.patch_jump_to_current(miss);
        // The frame of the access, the return address, RAX and the flags leave
        // RSP 8 bytes away from a multiple of 16.
        let mut emitter = X86Emitter::new(&mut self.code);
        if !is_load {
            emitter.emit_pop(rax);
        }
        emitter.emit_lea(rsp, rsp, -8);
        self.emit_shared_call(SharedCode::Access(helper));
        X86Emitter::new(&mut self.code).emit_lea(rsp, rsp, 8);
        self.emit_shared_branch(&[0x0F, 0x84], SharedCode::CalledFault); // jz
        if is_load {
            X86Emitter::new(&mut self.code).emit_mov_rr(rdi, rax, OpWidth::W64);
        }
        self.code.emit_u8(0xE9); // jmp .release
        let field = self.code.position();
        self.code
            .emit_i32((release as i64 - (field as i64 + 4)) as i32);
    }

    /// Body of [`SharedCode::CalledFault`]. The stack holds the guest flags,
    /// RAX, the return address of the access, and the guest RDI and RSI.
    pub(super) fn emit_called_fault_exit(&mut self) {
        let (rax, rbp, rsp, rsi, rdi) = (
            PhysReg::Rax,
            PhysReg::Rbp,
            PhysReg::Rsp,
            PhysReg::Rsi,
            PhysReg::Rdi,
        );
        let Some(first_pc) = self
            .shared_code
            .as_ref()
            .and_then(|shared| shared.accesses.first())
            .map(|first| first.guest_pc)
        else {
            unreachable!("only a called access leaves here");
        };
        let mut emitter = X86Emitter::new(&mut self.code);
        let field = emitter.emit_lea_pcrel(rdi, 0);
        emitter.emit_mov_rm(rsi, rsp, 16, OpWidth::W64);
        emitter.emit_sub_rr(rsi, rdi, OpWidth::W64);
        emitter.emit_lea(rdi, rdi, -i32::from(ENTRY_SIZE));
        let scan = self.code.position();
        self.code.emit_bytes(&[0x48, 0x83, 0xC7, ENTRY_SIZE]); // add rdi, ENTRY_SIZE
        self.code.emit_bytes(&[0x39, 0x37]); // cmp [rdi], esi
        self.code.emit_bytes(&[0x75, 0]); // jne .scan
        let distance = self.code.position() - scan;
        self.code
            .patch_u8(self.code.position() - 1, (distance as u8).wrapping_neg());
        if let Some(shared) = &mut self.shared_code {
            shared.table_field = Some(field);
        }

        self.code.emit_bytes(&[0x48, 0x63, 0x47, 0x04]); // movsxd rax, dword [rdi + 4]
        self.emit_movabs(rsi.encoding(), first_pc);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_add_rr(rax, rsi, OpWidth::W64);
        emitter.emit_mov_rm(rsi, rbp, X86_STATE_PTR_AT_RBP, OpWidth::W64);
        emitter.emit_mov_mr(rsi, X86_GUEST_EXIT_PC_OFFSET, rax, OpWidth::W64);
        emitter.emit_mov_rm(rax, rdi, 8, OpWidth::W32);
        self.code.emit_bytes(&[0x48, 0x01, 0x86]); // add [rsi + retired_count], rax
        self.code.emit_i32(X86_GUEST_RETIRED_COUNT_OFFSET);

        self.emit_restore_status_flags(host_supports_lahf_lm());
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_pop(rax);
        emitter.emit_pop(rdi); // return address
        emitter.emit_pop(rdi);
        emitter.emit_pop(rsi);
        // The place of the access can have more on the stack.
        self.emit_epilogue_from_frame_pointer();
    }

    /// Emit the entries of all called accesses behind the code.
    pub(super) fn emit_called_access_table(&mut self) -> Result<(), LowerError> {
        let Some(shared) = &mut self.shared_code else {
            return Ok(());
        };
        let Some(field) = shared.table_field.take() else {
            return Ok(());
        };
        let accesses = std::mem::take(&mut shared.accesses);
        self.code.align(4, 0xCC);
        let table = self.code.position();
        self.patch_rel32(field, table)?;
        let first_pc = accesses.first().map_or(0, |first| first.guest_pc);
        for access in accesses {
            let distance = access.return_pos as i64 - table as i64;
            let distance =
                i32::try_from(distance).map_err(|_| LowerError::RelocationOutOfRange {
                    offset: access.return_pos,
                    target: table,
                })?;
            self.code.emit_i32(distance);
            self.code
                .emit_i32(access.guest_pc.wrapping_sub(first_pc) as i32);
            self.code.emit_i32(access.retired);
        }
        Ok(())
    }
}

/// Host register of guest register `register`. RSP, RBP and the registers above
/// R15 are in the state.
pub(super) fn resident(register: u8) -> Option<PhysReg> {
    const REGISTERS: [PhysReg; 16] = [
        PhysReg::Rax,
        PhysReg::Rcx,
        PhysReg::Rdx,
        PhysReg::Rbx,
        PhysReg::Rsp,
        PhysReg::Rbp,
        PhysReg::Rsi,
        PhysReg::Rdi,
        PhysReg::R8,
        PhysReg::R9,
        PhysReg::R10,
        PhysReg::R11,
        PhysReg::R12,
        PhysReg::R13,
        PhysReg::R14,
        PhysReg::R15,
    ];
    if matches!(register, 4 | 5) {
        return None;
    }
    REGISTERS.get(usize::from(register)).copied()
}

/// Whether the displacement fits in the one of an instruction.
fn has_short_displacement(address: &FastTlbAddr) -> bool {
    let displacement = match *address {
        FastTlbAddr::Direct(_) | FastTlbAddr::Absolute(_) | FastTlbAddr::Narrow { .. } => {
            return true;
        }
        FastTlbAddr::BaseOffset(_, displacement) => displacement,
        FastTlbAddr::BaseIndexScale { disp, .. } => disp,
        FastTlbAddr::SegmentRel {
            base: None,
            index: None,
            ..
        } => return true,
        FastTlbAddr::SegmentRel { disp, .. } => disp,
    };
    i32::try_from(displacement).is_ok()
}

/// Blocks on a cycle of the control flow graph, by Tarjan's algorithm in time
/// linear in blocks and edges.
fn blocks_in_cycles(func: &SmirFunction) -> HashSet<BlockId> {
    const UNSEEN: usize = usize::MAX;

    let blocks = &func.blocks;
    let positions: FastHashMap<BlockId, usize> = blocks
        .iter()
        .enumerate()
        .map(|(position, block)| (block.id, position))
        .collect();
    let successors: Vec<Vec<usize>> = blocks
        .iter()
        .map(|block| {
            block
                .terminator
                .successors()
                .into_iter()
                .filter_map(|successor| positions.get(&successor).copied())
                .collect()
        })
        .collect();

    let mut order = vec![UNSEEN; blocks.len()];
    let mut lowest = vec![UNSEEN; blocks.len()];
    let mut open = vec![false; blocks.len()];
    let mut component = Vec::new();
    let mut path: Vec<(usize, usize)> = Vec::new();
    let mut next_order = 0;
    let mut cyclic = HashSet::new();
    for root in 0..blocks.len() {
        if order[root] != UNSEEN {
            continue;
        }
        path.push((root, 0));
        while let Some((block, edge)) = path.pop() {
            if edge == 0 {
                order[block] = next_order;
                lowest[block] = next_order;
                next_order += 1;
                component.push(block);
                open[block] = true;
            }
            if let Some(&successor) = successors[block].get(edge) {
                path.push((block, edge + 1));
                if order[successor] == UNSEEN {
                    path.push((successor, 0));
                } else if open[successor] {
                    lowest[block] = lowest[block].min(order[successor]);
                }
                continue;
            }
            if let Some(&(parent, _)) = path.last() {
                lowest[parent] = lowest[parent].min(lowest[block]);
            }
            if lowest[block] != order[block] {
                continue;
            }
            let first = component
                .iter()
                .rposition(|&member| member == block)
                .unwrap_or(0);
            let members = component.split_off(first);
            let repeated = members.len() > 1 || successors[block].contains(&block);
            for member in members {
                open[member] = false;
                if repeated {
                    cyclic.insert(blocks[member].id);
                }
            }
        }
    }
    cyclic
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::{ArchReg, FunctionId, VReg, X86Reg};
    use rax_smir::ir::{FunctionBuilder, Terminator};

    fn cyclic(edges: &[&[u32]]) -> Vec<u32> {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0);
        for index in 1..edges.len() {
            let block = builder.create_block(index as u64);
            assert_eq!(block, BlockId(index as u32));
        }
        for (index, targets) in edges.iter().enumerate() {
            builder.switch_to_block(BlockId(index as u32));
            builder.set_terminator(match targets {
                [] => Terminator::Return { values: vec![] },
                [target] => Terminator::Branch {
                    target: BlockId(*target),
                },
                [taken, other] => Terminator::CondBranch {
                    cond: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                    true_target: BlockId(*taken),
                    false_target: BlockId(*other),
                },
                _ => unreachable!(),
            });
        }
        let mut blocks: Vec<u32> = blocks_in_cycles(&builder.finish())
            .into_iter()
            .map(|block| block.0)
            .collect();
        blocks.sort_unstable();
        blocks
    }

    #[test]
    fn a_block_is_repeated_if_it_can_reach_itself() {
        // Straight code, and a diamond.
        assert_eq!(cyclic(&[&[1], &[2], &[]]), [] as [u32; 0]);
        assert_eq!(cyclic(&[&[1, 2], &[3], &[3], &[]]), [] as [u32; 0]);
        // A block that branches to itself, between two others.
        assert_eq!(cyclic(&[&[1], &[1, 2], &[]]), [1]);
        // A loop over the entry, with an exit.
        assert_eq!(cyclic(&[&[1], &[2, 3], &[0], &[]]), [0, 1, 2]);
        // Two loops with a block between them, which no path repeats.
        assert_eq!(
            cyclic(&[&[1], &[0, 2], &[3], &[4], &[3, 5], &[]]),
            [0, 1, 3, 4]
        );
        // An edge into a finished component closes no cycle.
        assert_eq!(cyclic(&[&[1, 2], &[], &[1, 3], &[2, 1]]), [2, 3]);
    }
}
