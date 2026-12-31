//! Uncategorized lowering helpers

use crate::lower::*;
use std::collections::HashMap;

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, X86OpHint};
use rax_smir::ir::types::{
    Address, ArchReg, MemWidth, OpWidth, SignExtend, SrcOperand, VReg, VecElementType, VecWidth,
    X86Reg,
};

use crate::regalloc::RegAlloc;
use crate::{CodeBuffer, LowerError, RelocKind, X86_GUEST_CS_L_OFFSET};

impl X86_64Lowerer {
    /// Create a new x86_64 lowerer
    pub fn new() -> Self {
        X86_64Lowerer {
            code: CodeBuffer::with_capacity(4096),
            regalloc: RegAlloc::new(),
            block_offsets: HashMap::new(),
            relocations: Vec::new(),
            pending_jumps: Vec::new(),
            guest_base: 0,
            pcrel_adjust: true,
            jit_fault_deopt_guards: false,
            guest_pcrel_lea_immediates: false,
            block_guest_pcs: HashMap::new(),
            x86_instruction_bytes: HashMap::new(),
            pending_cond: None,
            native_exits: std::collections::HashMap::new(),
            x86_instruction_retirement: false,
            allowance: None,
            blocks_without_flags: std::collections::HashSet::new(),
            looks_for_requests: false,
            next_layout_block: None,
            pending_counts: std::collections::HashMap::new(),
            unpublished_retirement: 0,
            instruction_end: None,
            retirement_hidden_from_helper: false,
            retirement_edge_stubs: Vec::new(),
            x86_mode32: false,
            x86_mode16: false,
            x86_stack16: false,
            x86_segmented: false,
            native_exit_edges: std::collections::HashMap::new(),
            budgeted_native_exit_edges: false,
            mem_helpers: false,
            preserve_vector_mem_helpers: false,
            preserve_vector_call_helpers: false,
            preserve_vector_system_helpers: false,
            avx_ymm16_vector_state: false,
            sse_xmm16_vector_state: false,
            native_vector_state_active: false,
            preserve_mmx_helpers: false,
            mmx_frame: false,
            narrow_vector_opmask_helpers: false,
            software_opmask_state: false,
            call_helpers: false,
            chained_calls: false,
            continuation_entries: Vec::new(),
            native_chaining: false,
            vector_frame: None,
            host_operands: jit::HostOperands::default(),
            shared_pages: jit::SharedPages::default(),
            parked_flags: jit::ParkedFlags::default(),
            flag_setters: jit::FlagSetters::default(),
            local_calls: jit::LocalCalls::default(),
            parked_entries: std::collections::HashSet::new(),
            refusal_exits: std::collections::HashSet::new(),
            epilogue_stack_patches: Vec::new(),
            block_phis: HashMap::new(),
            op_locked_regs: Vec::new(),
            op_temp_regs: Vec::new(),
            op_slot_regs: Vec::new(),
            pending_dst_spills: Vec::new(),
            host_scalar_caps: X86HostScalarCaps::all(),
            host_vector_caps: avx10::X86HostVectorCaps::all(),
            avx10_sw_bridge_enabled: false,
            fallback_blocks: HashMap::new(),
            in_lower_function: false,
            shared_code: None,
            compact_code: false,
            compact_block: false,
            #[cfg(test)]
            inline_shared_code: false,
            deferred_mem_slow_paths: Vec::new(),
            deferred_vector_mem_slow_paths: Vec::new(),
            deferred_operand_slow_paths: Vec::new(),
            deferred_strings: Vec::new(),
            deferred_x87: Vec::new(),
            deferred_vsib_loops: Vec::new(),
            deferred_register_pairs: Vec::new(),
            #[cfg(feature = "smir-jit")]
            deferred_masked_bytes: Vec::new(),
            staged_blocks: Default::default(),
            deferred_staged_accesses: Vec::new(),
            split_blocks: Default::default(),
            split_constants: Vec::new(),
            helper_call_count: 0,
            helper_blocks: Default::default(),
            refused_block: None,
            copies: None,
            page_loops_disabled: false,
        }
    }

    pub(crate) fn try_lower_push_pop(
        &mut self,
        ops: &[rax_smir::ir::ops::SmirOp],
        idx: usize,
    ) -> Result<Option<usize>, LowerError> {
        if idx + 1 >= ops.len() {
            return Ok(None);
        }

        match (&ops[idx].kind, &ops[idx + 1].kind) {
            (
                OpKind::Sub {
                    dst,
                    src1,
                    src2: SrcOperand::Imm(8),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
                OpKind::Store {
                    src,
                    addr: Address::Direct(addr_base),
                    width: MemWidth::B8,
                },
            ) if *dst == *src1 && self.is_rsp(*dst) && self.is_rsp(*addr_base) => {
                if let VReg::Imm(val) = src {
                    let hint = ops[idx + 1].x86_hint;
                    let mut emitter = X86Emitter::new(&mut self.code);
                    match hint {
                        Some(X86OpHint::PushImm8) => {
                            emitter.emit_push_imm8(*val as i8);
                            return Ok(Some(2));
                        }
                        Some(X86OpHint::PushImm32) => {
                            emitter.emit_push_imm32(*val as i32);
                            return Ok(Some(2));
                        }
                        _ => {}
                    }
                }

                if matches!(src, VReg::Arch(ArchReg::X86(X86Reg::Rsp))) {
                    return Ok(None);
                }
                let src_reg = self.get_reg(*src)?;
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_push(src_reg);
                return Ok(Some(2));
            }
            (
                OpKind::Load {
                    dst,
                    addr: Address::Direct(addr_base),
                    width: MemWidth::B8,
                    sign: SignExtend::Zero,
                },
                OpKind::Add {
                    dst: add_dst,
                    src1,
                    src2: SrcOperand::Imm(8),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            ) if *add_dst == *src1 && self.is_rsp(*add_dst) && self.is_rsp(*addr_base) => {
                if matches!(dst, VReg::Arch(ArchReg::X86(X86Reg::Rsp))) {
                    return Ok(None);
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_pop(dst_reg);
                return Ok(Some(2));
            }
            _ => {}
        }

        Ok(None)
    }

    pub(crate) fn try_lower_vmem_binop(
        &mut self,
        ops: &[rax_smir::ir::ops::SmirOp],
        idx: usize,
    ) -> Result<Option<usize>, LowerError> {
        let (tmp, addr, width) = match ops.get(idx).map(|op| &op.kind) {
            Some(OpKind::VLoad { dst, addr, width }) => (*dst, addr, *width),
            _ => return Ok(None),
        };

        if width != VecWidth::V128 {
            return Ok(None);
        }

        let op = match ops.get(idx + 1) {
            Some(op) => op,
            None => return Ok(None),
        };

        match &op.kind {
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } if *src2 == tmp && *dst == *src1 => {
                if *elem != VecElementType::I32 || *lanes != 4 {
                    return Ok(None);
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                if !dst_reg.is_vec() {
                    return Err(LowerError::InvalidOperand {
                        op: "VAdd".to_string(),
                        operand: "destination must be vector register".to_string(),
                    });
                }
                if let Some(enc_hint) = self.vec_hint(op.x86_hint) {
                    let enc = VecEncoding { width, ..enc_hint };
                    self.emit_vec_mem(enc, dst_reg, Some(dst_reg), addr)?;
                } else {
                    if self.vec_requires_vex(&[dst_reg]) {
                        return Ok(None);
                    }
                    let prefix = self.sse_prefix(op.x86_hint);
                    let opcode = self.sse_opcode(op.x86_hint, 0xFE);
                    self.emit_sse_mov_mem(prefix, opcode, dst_reg, addr)?;
                }
                return Ok(Some(2));
            }
            OpKind::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } if *src2 == tmp && *dst == *src1 => {
                if *elem != VecElementType::I32 || *lanes != 4 {
                    return Ok(None);
                }
                let dst_reg = self.get_dst_reg(*dst)?;
                if !dst_reg.is_vec() {
                    return Err(LowerError::InvalidOperand {
                        op: "VMul".to_string(),
                        operand: "destination must be vector register".to_string(),
                    });
                }
                if let Some(enc_hint) = self.vec_hint(op.x86_hint) {
                    let enc = VecEncoding { width, ..enc_hint };
                    self.emit_vec_mem(enc, dst_reg, Some(dst_reg), addr)?;
                } else {
                    if self.vec_requires_vex(&[dst_reg]) {
                        return Ok(None);
                    }
                    self.emit_sse_op38_mem(Some(0x66), 0x40, dst_reg, addr)?;
                }
                return Ok(Some(2));
            }
            _ => {}
        }

        Ok(None)
    }

    /// Whether the function is the code of a 64-bit code segment.
    pub(crate) fn lowers_mode64(&self) -> bool {
        !self.x86_mode32 && !self.x86_mode16
    }

    /// Compare CS.L of the guest with the mode of the function, jump if they
    /// are the `same` or not, and return the position of the displacement. RAX
    /// holds the state pointer. Flags change.
    pub(crate) fn emit_jump_if_code_mode(&mut self, same: bool) -> usize {
        self.code.emit_bytes(&[0x48, 0x83, 0xB8]); // cmp qword [rax+cs_l],0
        self.code.emit_u32(X86_GUEST_CS_L_OFFSET as u32);
        self.code.emit_u8(0);
        self.emit_jcc_placeholder(if same == self.lowers_mode64() {
            X86Cond::Ne
        } else {
            X86Cond::E
        })
    }

    pub(crate) fn emit_flag_preserving_stack_pop8(&mut self) {
        // lea rsp,[rsp+8]  (48 8D 64 24 08)
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8D);
        self.code.emit_u8(0x64);
        self.code.emit_u8(0x24);
        self.code.emit_u8(0x08);
    }

    /// Fix up all pending jumps
    pub(crate) fn fixup_jumps(&mut self) -> Result<(), LowerError> {
        for (offset, target, kind) in self.pending_jumps.drain(..).collect::<Vec<_>>() {
            let target_offset =
                self.block_offsets
                    .get(&target)
                    .ok_or_else(|| LowerError::UndefinedLabel {
                        label: format!("block_{}", target.0),
                    })?;

            match kind {
                RelocKind::PcRel32 => {
                    let rel = (*target_offset as i64) - (offset as i64) - 4;
                    if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                        return Err(LowerError::RelocationOutOfRange {
                            offset,
                            target: *target_offset,
                        });
                    }
                    self.code.patch_i32(offset, rel as i32);
                }
                RelocKind::PcRel8 => {
                    let rel = (*target_offset as i64) - (offset as i64) - 1;
                    if rel < -128 || rel > 127 {
                        return Err(LowerError::RelocationOutOfRange {
                            offset,
                            target: *target_offset,
                        });
                    }
                    self.code.patch_u8(offset, rel as i8 as u8);
                }
                _ => {}
            }
        }

        Ok(())
    }
}
