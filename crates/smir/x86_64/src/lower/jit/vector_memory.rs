use super::super::*;
use super::fast_tlb_vector::VectorMemAccess;
use rax_smir::abi::x86_64::{X86_JIT_VECTOR_LOAD_CLEAR, X86_JIT_VECTOR_LOAD_PLAIN_RAM};

impl X86_64Lowerer {
    /// Lower one architectural XMM/YMM/ZMM memory transfer through the vCPU
    /// MMU. The complete vector file is published before the helper call because
    /// SysV permits the callee to clobber every vector/opmask register. A failed
    /// helper leaves the addressed ZMM slot unchanged and exits at `guest_pc`,
    /// allowing the interpreter to deliver the precise memory exception.
    pub(crate) fn emit_jit_vector_mem_op(
        &mut self,
        guest_pc: u64,
        is_load: bool,
        vector: VReg,
        addr: &Address,
        width: VecWidth,
        hint: Option<X86OpHint>,
    ) -> Result<(), LowerError> {
        let index = Self::x86_vector_state_index(vector, width).ok_or_else(|| {
            LowerError::InvalidOperand {
                op: if is_load { "VLoad" } else { "VStore" }.to_string(),
                operand: "architectural vector register class must match transfer width"
                    .to_string(),
            }
        })?;
        let size = match width {
            VecWidth::V128 => 16u32,
            VecWidth::V256 => 32,
            VecWidth::V512 => 64,
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: if is_load { "VLoad" } else { "VStore" }.to_string(),
                    operand: format!("unsupported vector-memory width {width:?}"),
                });
            }
        };
        // Legacy SSE loads update only XMM[127:0]. VEX/EVEX loads clear every
        // architectural bit above the encoded vector length. The helper starts
        // from the old slot only for the legacy form, then commits atomically
        // after the complete MMU read succeeds.
        let zero_upper = is_load && !matches!(hint, Some(X86OpHint::SseMov { .. }));

        self.emit_jit_vector_mem_helper(guest_pc, is_load, index, addr, size, zero_upper, true)
    }

    /// Store the low scalar lane of an architectural XMM slot through the x86
    /// MMU helper. State-backed-only regions read the marshalled slot directly;
    /// a region that also executes native vector ops publishes/reloads the host
    /// vector file around the helper through `preserve_vector_mem_helpers`.
    pub(crate) fn emit_jit_xmm_state_store_op(
        &mut self,
        guest_pc: u64,
        vector: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let VReg::Arch(ArchReg::X86(X86Reg::Xmm(index @ 0..=15))) = vector else {
            return Err(LowerError::InvalidOperand {
                op: "X86Sse4aMovntStore".to_string(),
                operand: "source must be an encodable architectural XMM register".to_string(),
            });
        };
        let size = match width {
            MemWidth::B4 => 4,
            MemWidth::B8 => 8,
            _ => {
                return Err(LowerError::InvalidOperand {
                    op: "X86Sse4aMovntStore".to_string(),
                    operand: "width must be 4 or 8 bytes".to_string(),
                });
            }
        };
        if !self.mem_helpers {
            return Err(LowerError::UnsupportedOp {
                op: "X86Sse4aMovntStore requires JIT memory helpers".to_string(),
            });
        }

        self.emit_jit_vector_mem_helper(
            guest_pc,
            false,
            index,
            addr,
            size,
            false,
            self.preserve_vector_mem_helpers,
        )
    }

    /// Transfer `size` bytes between guest memory and one vector slot of
    /// `GuestRegs`, or the transfer slot `X86_JIT_VECTOR_SCRATCH_INDEX`. After
    /// a transfer through that slot the state also holds every host-resident
    /// vector register, so that a caller can borrow registers and restore them
    /// from the state.
    ///
    /// A hit in the inline TLB of 64-bit code completes without a call.
    pub(crate) fn emit_jit_vector_mem_helper(
        &mut self,
        guest_pc: u64,
        is_load: bool,
        index: u8,
        addr: &Address,
        size: u32,
        zero_upper: bool,
        preserve_vectors: bool,
    ) -> Result<(), LowerError> {
        let access = VectorMemAccess {
            guest_pc,
            is_load,
            index,
            size,
            alignment: 1,
            zero_upper,
            preserve_vectors,
            publish: true,
            plain_ram: false,
        };
        self.emit_vector_mem_access(access, addr)
    }

    /// Load `size` bytes like [`Self::emit_jit_vector_mem_helper`] from an
    /// address with this alignment, or 1, and clear the slot above them.
    pub(crate) fn emit_jit_aligned_vector_load(
        &mut self,
        guest_pc: u64,
        index: u8,
        addr: &Address,
        size: u32,
        alignment: u8,
    ) -> Result<(), LowerError> {
        let access = VectorMemAccess {
            guest_pc,
            is_load: true,
            index,
            size,
            alignment,
            zero_upper: true,
            preserve_vectors: true,
            publish: true,
            plain_ram: false,
        };
        self.emit_vector_mem_access(access, addr)
    }

    /// Fuse the alignment check of a move between a complete vector register
    /// and memory with its access.
    pub(super) fn try_lower_jit_aligned_vector_move(
        &mut self,
        block: &SmirBlock,
        index: usize,
    ) -> Result<Option<usize>, LowerError> {
        let [check, access, ..] = &block.ops[index..] else {
            return Ok(None);
        };
        let OpKind::X86CheckAlignment { addr, alignment } = &check.kind else {
            return Ok(None);
        };
        let (is_load, vector, target, width) = match &access.kind {
            OpKind::VLoad { dst, addr, width } => (true, *dst, addr, *width),
            OpKind::VStore { src, addr, width } => (false, *src, addr, *width),
            _ => return Ok(None),
        };
        let Some(index) = Self::x86_vector_state_index(vector, width) else {
            return Ok(None);
        };
        if access.guest_pc != check.guest_pc
            || target != addr
            || width.bytes() != u32::from(*alignment)
        {
            return Ok(None);
        }
        let access = VectorMemAccess {
            guest_pc: check.guest_pc,
            is_load,
            index,
            size: width.bytes(),
            alignment: *alignment,
            zero_upper: is_load && !matches!(access.x86_hint, Some(X86OpHint::SseMov { .. })),
            preserve_vectors: true,
            publish: true,
            plain_ram: false,
        };
        self.emit_vector_mem_access(access, addr)?;
        Ok(Some(2))
    }

    /// Emit one vector memory transfer, inline where possible.
    pub(in super::super) fn emit_vector_mem_access(
        &mut self,
        access: VectorMemAccess,
        addr: &Address,
    ) -> Result<(), LowerError> {
        if self.try_emit_inline_vector_access(access, addr)? {
            return Ok(());
        }
        self.emit_unpark_flags();
        self.emit_vector_mem_slow_path(&access, addr)
    }

    /// Publish the guest registers, call the vector memory helper and reload.
    /// A failed access restores the registers and leaves at `guest_pc`.
    pub(super) fn emit_vector_mem_slow_path(
        &mut self,
        access: &VectorMemAccess,
        addr: &Address,
    ) -> Result<(), LowerError> {
        let VectorMemAccess {
            guest_pc,
            is_load,
            index,
            size,
            alignment,
            zero_upper,
            preserve_vectors,
            plain_ram,
            ..
        } = *access;
        if alignment > 1 {
            self.emit_x86_check_alignment(guest_pc, addr, alignment)?;
        }
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq; stack remains 16-byte aligned
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        self.emit_helper_call_state(PhysReg::Rax, true, preserve_vectors);
        self.emit_x86_state_address_rsi(addr)?;

        self.code.emit_u8(0x48);
        self.code.emit_u8(0x89);
        self.code.emit_u8(0xC7); // mov rdi, rax (GuestRegs state)
        self.code.emit_u8(0xBA); // mov edx, vector index
        self.code.emit_u32(u32::from(index));
        self.code.emit_u8(0xB9); // mov ecx, byte size
        self.code.emit_u32(size);
        if is_load {
            self.code.emit_u8(0x41);
            self.code.emit_u8(0xB8); // mov r8d, flags
            let clear = u32::from(zero_upper) * X86_JIT_VECTOR_LOAD_CLEAR;
            let restricted = u32::from(plain_ram) * X86_JIT_VECTOR_LOAD_PLAIN_RAM;
            self.code.emit_u32(clear | restricted);
        }
        self.emit_host_c_helper_call(if is_load {
            X86_GUEST_VEC_LOAD_FN_OFFSET as u32
        } else {
            X86_GUEST_VEC_STORE_FN_OFFSET as u32
        });

        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x4D);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8); // mov rcx,[rbp+state_ptr]
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x85);
        self.code.emit_u8(0xC0); // test rax,rax
        let fault = self.emit_jcc_placeholder(X86Cond::E);

        self.emit_helper_call_state(PhysReg::Rcx, false, preserve_vectors);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
        self.code.emit_u8(0xE9);
        let done = self.code.position();
        self.code.emit_u32(0);

        self.patch_rel32_to_current(fault)?;
        self.emit_helper_call_state(PhysReg::Rcx, false, preserve_vectors);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D);
        self.emit_flag_preserving_stack_pop8();
        self.emit_native_exit(guest_pc);

        self.patch_rel32_to_current(done)?;
        Ok(())
    }
}
