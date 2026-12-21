//! Guest effective-address construction for helper-backed JIT memory operations.

use super::super::{X86_64Lowerer, X86Emitter};
use crate::smir::ir::types::{Address, ArchReg, DispSize, OpWidth, VReg, X86Reg};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{
    LowerError, X86_GUEST_CS_BASE_OFFSET, X86_GUEST_DS_BASE_OFFSET, X86_GUEST_ES_BASE_OFFSET,
    X86_GUEST_FS_BASE_OFFSET, X86_GUEST_GS_BASE_OFFSET, X86_GUEST_SS_BASE_OFFSET,
};

/// Map an x86 segment-base architectural register to its byte offset inside
/// `GuestRegs`.
#[inline]
pub(crate) fn x86_guest_segment_base_offset(segment: VReg) -> Option<i32> {
    match segment {
        VReg::Arch(ArchReg::X86(X86Reg::CsBase)) => Some(X86_GUEST_CS_BASE_OFFSET),
        VReg::Arch(ArchReg::X86(X86Reg::DsBase)) => Some(X86_GUEST_DS_BASE_OFFSET),
        VReg::Arch(ArchReg::X86(X86Reg::EsBase)) => Some(X86_GUEST_ES_BASE_OFFSET),
        VReg::Arch(ArchReg::X86(X86Reg::SsBase)) => Some(X86_GUEST_SS_BASE_OFFSET),
        VReg::Arch(ArchReg::X86(X86Reg::FsBase)) => Some(X86_GUEST_FS_BASE_OFFSET),
        VReg::Arch(ArchReg::X86(X86Reg::GsBase)) => Some(X86_GUEST_GS_BASE_OFFSET),
        _ => None,
    }
}

/// Match a canonical x86 stack pointer address (`[RSP]`, `[ESP]`, `[SP]`, or
/// segmented `SS:[ESP]` / `SS:[SP]`), returning `(stack_width, segmented)`.
#[inline]
pub(crate) fn match_x86_stack_address(addr: &Address) -> Option<(OpWidth, bool)> {
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let ss = VReg::Arch(ArchReg::X86(X86Reg::SsBase));
    match addr {
        Address::Direct(base) if *base == rsp => Some((OpWidth::W64, false)),
        Address::X86Addr32(inner) => match inner.as_ref() {
            Address::Direct(base) if *base == rsp => Some((OpWidth::W32, false)),
            Address::SegmentRel {
                segment,
                base: Some(base),
                index: None,
                scale: 1,
                disp: 0,
            } if *segment == ss && *base == rsp => Some((OpWidth::W32, true)),
            _ => None,
        },
        Address::X86Addr16(inner) => match inner.as_ref() {
            Address::Direct(base) if *base == rsp => Some((OpWidth::W16, false)),
            Address::SegmentRel {
                segment,
                base: Some(base),
                index: None,
                scale: 1,
                disp: 0,
            } if *segment == ss && *base == rsp => Some((OpWidth::W16, true)),
            _ => None,
        },
        _ => None,
    }
}

/// Build an x86 stack address `[RSP/ESP/SP + offset]` matching `stack_width`
/// and optional `SS.base` segmentation.
#[inline]
pub(crate) fn make_x86_stack_address(
    stack_width: OpWidth,
    segmented: bool,
    offset: i64,
) -> Address {
    let rsp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    let inner = if segmented && stack_width != OpWidth::W64 {
        Address::SegmentRel {
            segment: VReg::Arch(ArchReg::X86(X86Reg::SsBase)),
            base: Some(rsp),
            index: None,
            scale: 1,
            disp: offset,
        }
    } else if offset == 0 {
        Address::Direct(rsp)
    } else {
        Address::BaseOffset {
            base: rsp,
            offset,
            disp_size: DispSize::Auto,
        }
    };
    match stack_width {
        OpWidth::W16 => Address::X86Addr16(Box::new(inner)),
        OpWidth::W32 => Address::X86Addr32(Box::new(inner)),
        _ => inner,
    }
}

impl X86_64Lowerer {
    pub(crate) fn emit_jit_mem_effective_address(
        &mut self,
        addr: &Address,
        address_size_32: bool,
    ) -> Result<(), LowerError> {
        if let Address::X86Addr16(inner) = addr {
            if address_size_32 {
                return Err(LowerError::InvalidOperand {
                    op: "jit-mem addr16".to_string(),
                    operand: "nested explicit addr16 address".to_string(),
                });
            }
            return self.emit_jit_mem_effective_address_addr16_general(inner);
        }
        if let Address::X86Addr32(inner) = addr {
            if address_size_32 {
                return Err(LowerError::InvalidOperand {
                    op: "jit-mem addr32".to_string(),
                    operand: "nested explicit addr32 address".to_string(),
                });
            }
            return self.emit_jit_mem_effective_address(inner, true);
        }

        // --- effective guest address into RSI (enc 6), reading base/index from
        //     the struct (state ptr in RAX) ---
        if address_size_32 {
            match addr {
                Address::Direct(VReg::Arch(ArchReg::X86(X86Reg::Rdi))) => {
                    self.emit_struct_mov(PhysReg::Rax, 6, 7 * 8, false);
                    self.code.emit_u8(0x89);
                    self.code.emit_u8(0xF6); // mov esi,esi: zero-extend EDI
                }
                Address::BaseOffset {
                    base: VReg::Arch(ArchReg::X86(X86Reg::Rdi)),
                    offset,
                    ..
                } => {
                    self.emit_struct_mov(PhysReg::Rax, 6, 7 * 8, false);
                    self.code.emit_u8(0x89);
                    self.code.emit_u8(0xF6); // mov esi,esi
                    if *offset != 0 {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_add_ri(PhysReg::Rsi, *offset, OpWidth::W32);
                    }
                }
                Address::SegmentRel {
                    segment,
                    base: Some(VReg::Arch(ArchReg::X86(X86Reg::Rdi))),
                    index: None,
                    scale: 1,
                    disp,
                } => {
                    let Some(seg_off) = x86_guest_segment_base_offset(*segment) else {
                        return Err(LowerError::UnsupportedOp {
                            op: "jit-mem addr32: unsupported segment".to_string(),
                        });
                    };
                    self.emit_struct_mov(PhysReg::Rax, 6, seg_off, false); // rsi = segment base
                    self.emit_struct_mov(PhysReg::Rax, 7, 7 * 8, false); // rdi = guest RDI
                    self.code.emit_u8(0x89);
                    self.code.emit_u8(0xFF); // mov edi,edi
                    if *disp != 0 {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_add_ri(PhysReg::Rdi, *disp, OpWidth::W32);
                    }
                    self.code.emit_u8(0x48);
                    self.code.emit_u8(0x01);
                    self.code.emit_u8(0xFE); // add rsi,rdi
                }
                _ => self.emit_jit_mem_effective_address_addr32_general(addr)?,
            }
        } else {
            match addr {
                Address::Direct(b) => {
                    let b = self.jit_arch_enc(*b)?;
                    self.emit_struct_mov(PhysReg::Rax, 6, (b as i32) * 8, false);
                }
                Address::BaseOffset { base, offset, .. } => {
                    let b = self.jit_arch_enc(*base)?;
                    self.emit_struct_mov(PhysReg::Rax, 6, (b as i32) * 8, false);
                    self.emit_add_rsi_imm(*offset)?;
                }
                Address::BaseIndexScale {
                    base,
                    index,
                    scale,
                    disp,
                    ..
                } => {
                    match base {
                        Some(b) => {
                            let b = self.jit_arch_enc(*b)?;
                            self.emit_struct_mov(PhysReg::Rax, 6, (b as i32) * 8, false);
                        }
                        None => {
                            // xor rsi, rsi  (48 31 F6)
                            self.code.emit_u8(0x48);
                            self.code.emit_u8(0x31);
                            self.code.emit_u8(0xF6);
                        }
                    }
                    let i = self.jit_arch_enc(*index)?;
                    self.emit_struct_mov(PhysReg::Rax, 7, (i as i32) * 8, false); // rdi = index
                    let sh = (*scale as u32).trailing_zeros() as u8; // 1->0,2->1,4->2,8->3
                    if sh > 0 {
                        // shl rdi, sh  (48 C1 E7 ib)
                        self.code.emit_u8(0x48);
                        self.code.emit_u8(0xC1);
                        self.code.emit_u8(0xE7);
                        self.code.emit_u8(sh);
                    }
                    // add rsi, rdi  (48 01 FE)
                    self.code.emit_u8(0x48);
                    self.code.emit_u8(0x01);
                    self.code.emit_u8(0xFE);
                    self.emit_add_rsi_imm(*disp as i64)?;
                }
                Address::Absolute(a) => self.emit_movabs(6, *a),
                Address::PcRel { offset, base, .. } => {
                    let b = base.ok_or_else(|| LowerError::UnsupportedOp {
                        op: "jit-mem: pcrel without base".to_string(),
                    })?;
                    self.emit_movabs(6, b.wrapping_add(*offset as u64));
                }
                Address::SegmentRel {
                    segment,
                    base,
                    index,
                    scale,
                    disp,
                } => {
                    // [segment_base + base + index*scale + disp]. The segment base is
                    // not a GPR, so it is read from a dedicated GuestRegs slot
                    // (fs_base / gs_base) rather than a gpr[] slot.
                    let Some(seg_off) = x86_guest_segment_base_offset(*segment) else {
                        return Err(LowerError::UnsupportedOp {
                            op: "jit-mem: SegmentRel with unsupported segment".to_string(),
                        });
                    };
                    self.emit_struct_mov(PhysReg::Rax, 6, seg_off, false); // rsi = seg base
                    if let Some(b) = base {
                        let b = self.jit_arch_enc(*b)?;
                        self.emit_struct_mov(PhysReg::Rax, 7, (b as i32) * 8, false); // rdi = base
                        // add rsi, rdi  (48 01 FE)
                        self.code.emit_u8(0x48);
                        self.code.emit_u8(0x01);
                        self.code.emit_u8(0xFE);
                    }
                    if let Some(idx) = index {
                        let i = self.jit_arch_enc(*idx)?;
                        self.emit_struct_mov(PhysReg::Rax, 7, (i as i32) * 8, false); // rdi = index
                        let sh = (*scale as u32).trailing_zeros() as u8;
                        if sh > 0 {
                            // shl rdi, sh  (48 C1 E7 ib)
                            self.code.emit_u8(0x48);
                            self.code.emit_u8(0xC1);
                            self.code.emit_u8(0xE7);
                            self.code.emit_u8(sh);
                        }
                        // add rsi, rdi  (48 01 FE)
                        self.code.emit_u8(0x48);
                        self.code.emit_u8(0x01);
                        self.code.emit_u8(0xFE);
                    }
                    self.emit_add_rsi_imm(*disp)?;
                }
                _ => {
                    return Err(LowerError::UnsupportedOp {
                        op: "jit-mem: unsupported address form".to_string(),
                    });
                }
            }
        }
        Ok(())
    }

    /// General state-backed x86 addr16 builder: evaluates offset modulo 2^16
    /// into RSI (zero-extended to 64 bits), then adds optional FS/GS base.
    fn emit_jit_mem_effective_address_addr16_general(
        &mut self,
        addr: &Address,
    ) -> Result<(), LowerError> {
        let mask_esi_u16 = |this: &mut Self| {
            // and esi, 0xFFFF (81 E6 FF FF 00 00) — zero-extends low 16 bits to RSI
            this.code.emit_u8(0x81);
            this.code.emit_u8(0xE6);
            this.code.emit_u32(0xFFFF);
        };
        match addr {
            Address::X86Addr16(_) | Address::X86Addr32(_) => {
                return Err(LowerError::InvalidOperand {
                    op: "jit-mem addr16".to_string(),
                    operand: "nested explicit addr16/addr32 address".to_string(),
                });
            }
            Address::Direct(base) => {
                self.emit_jit_addr32_offset(Some(*base), None, 1, 0)?;
                mask_esi_u16(self);
            }
            Address::BaseOffset { base, offset, .. } => {
                self.emit_jit_addr32_offset(Some(*base), None, 1, *offset)?;
                mask_esi_u16(self);
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                self.emit_jit_addr32_offset(*base, Some(*index), *scale, i64::from(*disp))?;
                mask_esi_u16(self);
            }
            Address::Absolute(offset) => {
                self.code.emit_u8(0xBE); // mov esi, imm32
                self.code.emit_u32(u32::from(*offset as u16));
            }
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => {
                let Some(segment_offset) = x86_guest_segment_base_offset(*segment) else {
                    return Err(LowerError::UnsupportedOp {
                        op: "jit-mem addr16: unsupported segment".to_string(),
                    });
                };
                self.emit_jit_addr32_offset(*base, *index, *scale, *disp)?;
                mask_esi_u16(self);
                self.emit_struct_mov(PhysReg::Rax, 7, segment_offset, false);
                self.code.emit_u8(0x48);
                self.code.emit_u8(0x01);
                self.code.emit_u8(0xFE); // add rsi, rdi after 16-bit wrap
            }
            Address::PcRel { .. } | Address::GpRel { .. } => {
                return Err(LowerError::UnsupportedOp {
                    op: "jit-mem addr16: unsupported address form".to_string(),
                });
            }
        }
        Ok(())
    }

    /// General state-backed x86 addr32 builder. The special RDI-only cases in
    /// `emit_jit_mem_effective_address` retain their established byte sequences;
    /// this path covers every other architectural GPR, SIB shape, absolute
    /// offset, and FS/GS-relative form.
    fn emit_jit_mem_effective_address_addr32_general(
        &mut self,
        addr: &Address,
    ) -> Result<(), LowerError> {
        match addr {
            Address::X86Addr16(_) | Address::X86Addr32(_) => {
                return Err(LowerError::InvalidOperand {
                    op: "jit-mem addr32".to_string(),
                    operand: "nested explicit addr32 address".to_string(),
                });
            }
            Address::Direct(base) => {
                self.emit_jit_addr32_offset(Some(*base), None, 1, 0)?;
            }
            Address::BaseOffset { base, offset, .. } => {
                self.emit_jit_addr32_offset(Some(*base), None, 1, *offset)?;
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                self.emit_jit_addr32_offset(*base, Some(*index), *scale, i64::from(*disp))?;
            }
            Address::Absolute(offset) => {
                self.code.emit_u8(0xBE); // mov esi, imm32
                self.code.emit_u32(*offset as u32);
            }
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => {
                let Some(segment_offset) = x86_guest_segment_base_offset(*segment) else {
                    return Err(LowerError::UnsupportedOp {
                        op: "jit-mem addr32: unsupported segment".to_string(),
                    });
                };
                self.emit_jit_addr32_offset(*base, *index, *scale, *disp)?;
                self.emit_struct_mov(PhysReg::Rax, 7, segment_offset, false);
                self.code.emit_u8(0x48);
                self.code.emit_u8(0x01);
                self.code.emit_u8(0xFE); // add rsi,rdi after offset zero-extension
            }
            Address::PcRel { .. } | Address::GpRel { .. } => {
                return Err(LowerError::UnsupportedOp {
                    op: "jit-mem addr32: unsupported address form".to_string(),
                });
            }
        }
        Ok(())
    }

    /// Evaluate `base + index*scale + displacement` modulo 2^32 into RSI.
    fn emit_jit_addr32_offset(
        &mut self,
        base: Option<VReg>,
        index: Option<VReg>,
        scale: u8,
        disp: i64,
    ) -> Result<(), LowerError> {
        if !matches!(scale, 1 | 2 | 4 | 8) {
            return Err(LowerError::UnsupportedOp {
                op: format!("jit-mem addr32: invalid scale {scale}"),
            });
        }

        if let Some(base) = base {
            let guest_index = self.jit_arch_enc(base)?;
            self.emit_struct_mov(PhysReg::Rax, 6, i32::from(guest_index) * 8, false);
            self.code.emit_u8(0x89);
            self.code.emit_u8(0xF6); // mov esi,esi
        } else {
            self.code.emit_u8(0x31);
            self.code.emit_u8(0xF6); // xor esi,esi
        }

        if let Some(index) = index {
            let guest_index = self.jit_arch_enc(index)?;
            self.emit_struct_mov(PhysReg::Rax, 7, i32::from(guest_index) * 8, false);
            self.code.emit_u8(0x89);
            self.code.emit_u8(0xFF); // mov edi,edi
            let shift = scale.trailing_zeros() as u8;
            if shift != 0 {
                self.code.emit_u8(0xC1);
                self.code.emit_u8(0xE7);
                self.code.emit_u8(shift); // shl edi, shift
            }
            self.code.emit_u8(0x01);
            self.code.emit_u8(0xFE); // add esi,edi
        }

        if disp != 0 {
            self.code.emit_u8(0x81);
            self.code.emit_u8(0xC6);
            self.code.emit_u32(disp as u32); // add esi, imm32
        }
        Ok(())
    }
}
