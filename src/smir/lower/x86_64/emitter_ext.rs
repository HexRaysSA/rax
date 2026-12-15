//! Extended `X86Emitter` encoding helpers and fail-closed wrappers (Track D).
//!
//! Keeps `emitter.rs` focused while adding missing VEX/EVEX/SSE/LOCK/barrier/
//! prefetch/atomic helpers and fallible variants of `emit_modrm_abs`,
//! `emit_bswap`, `emit_rep_stos`, and `emit_rep_movs`.

use crate::smir::ir::ops::{X86SsePrefix, X86VecMap};
use crate::smir::ir::types::{DispSize, MemWidth, OpWidth, VecWidth};
use crate::smir::lower::LowerError;
use crate::smir::lower::regalloc::PhysReg;

use super::X86Emitter;

/// Segment prefix selector for `X86Emitter::emit_seg_prefix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86SegPrefix {
    Fs,
    Gs,
}

impl<'a> X86Emitter<'a> {
    /// Byte offset of the next instruction, for local relative branches.
    pub(crate) fn position(&self) -> usize {
        self.code.position()
    }

    /// Validate that an absolute 64-bit guest address fits in x86-64's
    /// sign-extended 32-bit SIB `[disp32]` encoding (`i32::MIN..=i32::MAX`).
    pub(crate) fn check_abs_disp32(&self, addr: u64) -> Result<i32, LowerError> {
        i32::try_from(addr as i64).map_err(|_| LowerError::RelocationOutOfRange {
            offset: self.code.position(),
            target: addr as usize,
        })
    }

    /// Fail-closed version of `emit_modrm_abs`: rejects 64-bit addresses outside
    /// `[i32::MIN, i32::MAX]` instead of silently truncating `addr as u32`.
    pub fn try_emit_modrm_abs(&mut self, reg: PhysReg, addr: u64) -> Result<(), LowerError> {
        let disp = self.check_abs_disp32(addr)?;
        self.emit_modrm(0b00, reg, PhysReg::Rsp); // rm=100 signals SIB
        self.code.emit_u8(0x25); // scale=0, index=RSP(4), base=RBP(5) -> [disp32]
        self.code.emit_i32(disp);
        Ok(())
    }

    /// Fail-closed `BSWAP r32/r64`: returns `Err` for unsupported widths
    /// (`W8`, `W16`, `W128`) instead of silently emitting 0 bytes.
    pub fn try_emit_bswap(&mut self, reg: PhysReg, width: OpWidth) -> Result<(), LowerError> {
        match width {
            OpWidth::W32 | OpWidth::W64 => {
                self.emit_bswap(reg, width);
                Ok(())
            }
            _ => Err(LowerError::InvalidOperand {
                op: "BSWAP".to_string(),
                operand: format!("unsupported width {width:?}"),
            }),
        }
    }

    /// Fail-closed `REP STOS`: validates scalar width (`B1`/`B2`/`B4`/`B8`)
    /// before emitting `0xF3` so wider widths never leave a dangling prefix.
    pub fn try_emit_rep_stos(&mut self, width: MemWidth) -> Result<(), LowerError> {
        if !matches!(
            width,
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 | MemWidth::B8
        ) {
            return Err(LowerError::InvalidOperand {
                op: "REP STOS".to_string(),
                operand: format!("unsupported width {width:?}"),
            });
        }
        self.emit_rep_stos(width);
        Ok(())
    }

    /// Fail-closed `REP MOVS`: validates scalar width (`B1`/`B2`/`B4`/`B8`)
    /// before emitting `0xF3` so wider widths never leave a dangling prefix.
    pub fn try_emit_rep_movs(&mut self, width: MemWidth) -> Result<(), LowerError> {
        if !matches!(
            width,
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 | MemWidth::B8
        ) {
            return Err(LowerError::InvalidOperand {
                op: "REP MOVS".to_string(),
                operand: format!("unsupported width {width:?}"),
            });
        }
        self.emit_rep_movs(width);
        Ok(())
    }

    /// Emit `LOCK` prefix (`F0h`).
    pub fn emit_lock_prefix(&mut self) {
        self.code.emit_u8(0xF0);
    }

    /// Emit `FS:` (`64h`) or `GS:` (`65h`) segment override prefix.
    pub fn emit_seg_prefix(&mut self, seg: X86SegPrefix) {
        self.code.emit_u8(match seg {
            X86SegPrefix::Fs => 0x64,
            X86SegPrefix::Gs => 0x65,
        });
    }

    /// Emit `LFENCE` (`0F AE E8`).
    pub fn emit_lfence(&mut self) {
        self.code.emit_bytes(&[0x0F, 0xAE, 0xE8]);
    }

    /// Emit `SFENCE` (`0F AE F8`).
    pub fn emit_sfence(&mut self) {
        self.code.emit_bytes(&[0x0F, 0xAE, 0xF8]);
    }

    /// Emit `PAUSE` (`F3 90`).
    pub fn emit_pause(&mut self) {
        self.code.emit_bytes(&[0xF3, 0x90]);
    }

    /// Emit `SERIALIZE` (`0F 01 E8`).
    pub fn emit_serialize(&mut self) {
        self.code.emit_bytes(&[0x0F, 0x01, 0xE8]);
    }

    /// Emit `VZEROUPPER` (`C5 F8 77`).
    pub fn emit_vzeroupper(&mut self) {
        self.code.emit_bytes(&[0xC5, 0xF8, 0x77]);
    }

    /// Emit `VZEROALL` (`C5 FC 77`).
    pub fn emit_vzeroall(&mut self) {
        self.code.emit_bytes(&[0xC5, 0xFC, 0x77]);
    }

    /// Emit `PREFETCHT0 [base + disp]` (`0F 18 /1`).
    pub fn emit_prefetcht0_disp(&mut self, base: PhysReg, disp: i32, disp_size: DispSize) {
        if base.is_extended() {
            self.code.emit_u8(0x41);
        }
        self.code.emit_bytes(&[0x0F, 0x18]);
        self.emit_modrm_mem_disp(PhysReg::Rcx, base, disp, disp_size); // /1
    }

    /// Emit `PREFETCHNTA [base + disp]` (`0F 18 /0`).
    pub fn emit_prefetchnta_disp(&mut self, base: PhysReg, disp: i32, disp_size: DispSize) {
        if base.is_extended() {
            self.code.emit_u8(0x41);
        }
        self.code.emit_bytes(&[0x0F, 0x18]);
        self.emit_modrm_mem_disp(PhysReg::Rax, base, disp, disp_size); // /0
    }

    /// Emit `PREFETCHW [base + disp]` (`0F 0D /1`).
    pub fn emit_prefetchw_disp(&mut self, base: PhysReg, disp: i32, disp_size: DispSize) {
        if base.is_extended() {
            self.code.emit_u8(0x41);
        }
        self.code.emit_bytes(&[0x0F, 0x0D]);
        self.emit_modrm_mem_disp(PhysReg::Rcx, base, disp, disp_size); // /1
    }

    /// Emit 3-operand VEX register instruction with an `imm8` operand:
    /// `VEX.{width}.{pp}.{map}.W{w} opcode reg, vvvv, rm, imm8`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_vex_rrr_imm(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        dst: PhysReg,
        src1: PhysReg,
        src2: PhysReg,
        imm: u8,
    ) {
        self.emit_vex_prefix(
            map,
            pp,
            width,
            w,
            dst.vec_ext(),
            0,
            src2.vec_ext(),
            src1.encoding(),
        );
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src2);
        self.code.emit_u8(imm);
    }

    /// Emit 2-operand VEX register instruction with an `imm8` operand
    /// (`vvvv = 0`, encoded as `1111b`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_vex_rr_imm(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        dst: PhysReg,
        src: PhysReg,
        imm: u8,
    ) {
        self.emit_vex_prefix(map, pp, width, w, dst.vec_ext(), 0, src.vec_ext(), 0);
        self.code.emit_u8(opcode);
        self.emit_modrm_rr(dst, src);
        self.code.emit_u8(imm);
    }

    /// Emit VEX `[base + disp]` memory-operand instruction.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_vex_rm_disp(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        reg: PhysReg,
        vvvv: u8,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
    ) {
        self.emit_vex_prefix(
            map,
            pp,
            width,
            w,
            reg.vec_ext(),
            0,
            u8::from(base.is_extended()),
            vvvv,
        );
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
    }

    /// Emit VEX `[base + index*scale + disp]` SIB memory-operand instruction.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_vex_rm_sib(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        reg: PhysReg,
        vvvv: u8,
        base: Option<PhysReg>,
        index: PhysReg,
        scale: u8,
        disp: i32,
        disp_size: DispSize,
    ) {
        self.emit_vex_prefix(
            map,
            pp,
            width,
            w,
            reg.vec_ext(),
            u8::from(index.is_extended()),
            u8::from(base.is_some_and(PhysReg::is_extended)),
            vvvv,
        );
        self.code.emit_u8(opcode);
        self.emit_modrm_sib_disp(reg, base, index, scale, disp, disp_size);
    }

    /// Emit VEX `[rip + disp32]` PC-relative memory-operand instruction,
    /// returning the displacement byte offset for relocation patching.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_vex_rm_pcrel(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        opcode: u8,
        reg: PhysReg,
        vvvv: u8,
        disp: i32,
    ) -> usize {
        self.emit_vex_prefix(map, pp, width, w, reg.vec_ext(), 0, 0, vvvv);
        self.code.emit_u8(opcode);
        self.emit_modrm_pcrel(reg, disp)
    }

    /// Emit a complete 4-byte EVEX prefix with explicit `aaa`, `z`, `b` (broadcast/
    /// SAE/ER), and `x2` (APX `X4` bit 2 of P1, inverted; `0` encodes standard `U=1`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_evex_prefix_full(
        &mut self,
        map: X86VecMap,
        pp: X86SsePrefix,
        width: VecWidth,
        w: bool,
        r: u8,
        x: u8,
        b: u8,
        r2: u8,
        x2: u8,
        b2: u8,
        vvvv: u8,
        aaa: u8,
        z: bool,
        broadcast_or_sae: bool,
    ) {
        let pp_bits = Self::vex_pp_bits(pp);
        let vvvv_low = vvvv & 0x0F;
        let vvvv_high = (vvvv >> 4) & 0x01;
        let vvvv_inv = (!vvvv_low) & 0x0F;
        let vprime_inv = if vvvv_high != 0 { 0 } else { 1 };
        let r_inv = if r != 0 { 0 } else { 1 };
        let x_or_b2_inv = if x != 0 || b2 != 0 { 0 } else { 1 };
        let b_inv = if b != 0 { 0 } else { 1 };
        let r2_inv = if r2 != 0 { 0 } else { 1 };
        let u_bit = if x2 != 0 { 0 } else { 1 };

        let l_bits = match width {
            VecWidth::V128 | VecWidth::V64 => 0,
            VecWidth::V256 => 1,
            VecWidth::V512 => 2,
        };

        self.code.emit_u8(0x62);
        let map_bits = Self::vex_map_bits(map) & 0x0F;
        let byte2 = (r_inv << 7) | (x_or_b2_inv << 6) | (b_inv << 5) | (r2_inv << 4) | map_bits;
        let byte3 = ((w as u8) << 7) | (vvvv_inv << 3) | (u_bit << 2) | pp_bits;
        let byte4 = ((z as u8) << 7)
            | (l_bits << 5)
            | ((broadcast_or_sae as u8) << 4)
            | (vprime_inv << 3)
            | (aaa & 0x07);
        self.code.emit_u8(byte2);
        self.code.emit_u8(byte3);
        self.code.emit_u8(byte4);
    }

    /// Emit legacy SSE `0F 3A` memory-source instruction with `imm8`:
    /// `[prefix] [REX] 0F 3A opcode reg, [base + disp], imm8`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_sse_op3a_rm_disp(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        imm: u8,
    ) {
        if let Some(p) = prefix {
            self.code.emit_u8(p);
        }
        self.emit_rex_for_xmm_mem(reg, base, None);
        self.code.emit_bytes(&[0x0F, 0x3A, opcode]);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
        self.code.emit_u8(imm);
    }

    /// Emit legacy SSE `0F` register-register instruction with `imm8`:
    /// `[prefix] [REX] 0F opcode reg, rm, imm8` (e.g. `SHUFPS`, `CMPPS`, `PSHUFD`).
    pub fn emit_sse_op0f_rr_imm(
        &mut self,
        prefix: Option<u8>,
        opcode: u8,
        reg: PhysReg,
        rm: PhysReg,
        imm: u8,
    ) {
        if let Some(p) = prefix {
            self.code.emit_u8(p);
        }
        self.emit_rex_for_xmm(reg, rm);
        self.code.emit_bytes(&[0x0F, opcode]);
        self.emit_modrm_rr(reg, rm);
        self.code.emit_u8(imm);
    }

    /// Emit `CMPXCHG [base + disp], src` (without `LOCK`; caller emits
    /// `emit_lock_prefix()` when atomic). Compares `AL/AX/EAX/RAX` with memory.
    pub fn emit_cmpxchg_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, src, base, None);
        let opcode = if width == OpWidth::W8 { 0xB0 } else { 0xB1 };
        self.code.emit_bytes(&[0x0F, opcode]);
        self.emit_modrm_mem_disp(src, base, disp, disp_size);
    }

    /// Emit `XADD [base + disp], src` (without `LOCK`; caller emits
    /// `emit_lock_prefix()` when atomic).
    pub fn emit_xadd_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, src, base, None);
        let opcode = if width == OpWidth::W8 { 0xC0 } else { 0xC1 };
        self.code.emit_bytes(&[0x0F, opcode]);
        self.emit_modrm_mem_disp(src, base, disp, disp_size);
    }

    /// Emit `CMPXCHG16B [base + disp]` (`48/49 0F C7 /1`; caller emits
    /// `emit_lock_prefix()` when atomic). Compares `RDX:RAX`, writes `RCX:RBX`.
    pub fn emit_cmpxchg16b_disp(&mut self, base: PhysReg, disp: i32, disp_size: DispSize) {
        let rex = 0x48 | u8::from(base.is_extended());
        self.code.emit_u8(rex);
        self.code.emit_bytes(&[0x0F, 0xC7]);
        self.emit_modrm_mem_disp(PhysReg::Rcx, base, disp, disp_size); // /1
    }

    /// Emit `XCHG [base + disp], reg` (implicitly locked on memory operands).
    pub fn emit_xchg_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        reg: PhysReg,
        width: OpWidth,
    ) {
        self.emit_rex_for_width_mem_reg(width, reg, base, None);
        let opcode = if width == OpWidth::W8 { 0x86 } else { 0x87 };
        self.code.emit_u8(opcode);
        self.emit_modrm_mem_disp(reg, base, disp, disp_size);
    }

    /// Emit `KMOVQ k_dst, k_src` (`VEX.L0.0F.W1 90 /r`).
    pub fn emit_kmovq_rr(&mut self, dst: u8, src: u8) {
        self.code
            .emit_bytes(&[0xC4, 0xE1, 0xF8, 0x90, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    /// Emit `KMOVQ k_dst, [base + disp]` (`VEX.L0.0F.W1 90 /r`).
    pub fn emit_kmovq_rm_disp(&mut self, dst: u8, base: PhysReg, disp: i32, disp_size: DispSize) {
        let b_inv = u8::from(!base.is_extended());
        self.code
            .emit_bytes(&[0xC4, 0xC1 | (b_inv << 5), 0xF8, 0x90]);
        self.emit_modrm_mem_disp(Self::digit_reg(dst & 7), base, disp, disp_size);
    }

    /// Emit `KMOVQ [base + disp], k_src` (`VEX.L0.0F.W1 91 /r`).
    pub fn emit_kmovq_mr_disp(&mut self, base: PhysReg, disp: i32, disp_size: DispSize, src: u8) {
        let b_inv = u8::from(!base.is_extended());
        self.code
            .emit_bytes(&[0xC4, 0xC1 | (b_inv << 5), 0xF8, 0x91]);
        self.emit_modrm_mem_disp(Self::digit_reg(src & 7), base, disp, disp_size);
    }

    /// Emit MMX `MOVQ mm_dst, mm_src` (`0F 6F /r`).
    pub fn emit_mmx_movq_rr(&mut self, dst: PhysReg, src: PhysReg) {
        self.code.emit_bytes(&[0x0F, 0x6F]);
        self.emit_modrm_rr(dst, src);
    }

    /// Emit MMX `MOVQ mm_dst, [base + disp]` (`0F 6F /r`).
    pub fn emit_mmx_movq_rm_disp(
        &mut self,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
    ) {
        if base.is_extended() {
            self.code.emit_u8(0x41);
        }
        self.code.emit_bytes(&[0x0F, 0x6F]);
        self.emit_modrm_mem_disp(dst, base, disp, disp_size);
    }

    /// Emit MMX `MOVQ [base + disp], mm_src` (`0F 7F /r`).
    pub fn emit_mmx_movq_mr_disp(
        &mut self,
        base: PhysReg,
        disp: i32,
        disp_size: DispSize,
        src: PhysReg,
    ) {
        if base.is_extended() {
            self.code.emit_u8(0x41);
        }
        self.code.emit_bytes(&[0x0F, 0x7F]);
        self.emit_modrm_mem_disp(src, base, disp, disp_size);
    }

    /// Emit EVEX `VMOVDQU64 dst, src` (`EVEX.{128|256|512}.F3.0F.W1 6F /r`).
    pub fn emit_evex_vmovdqu64_rr(&mut self, width: VecWidth, dst: PhysReg, src: PhysReg) {
        self.emit_evex_prefix_full(
            X86VecMap::Map0F,
            X86SsePrefix::Rep,
            width,
            true,
            dst.vec_ext(),
            0,
            src.vec_ext(),
            dst.vec_ext2(),
            0,
            src.vec_ext2(),
            0,
            0,
            false,
            false,
        );
        self.code.emit_u8(0x6F);
        self.emit_modrm_rr(dst, src);
    }

    /// Emit EVEX `VMOVDQU64 dst, [base + disp32]` with unscaled `disp32` so
    /// EVEX compressed-displacement scaling never alters arbitrary stack offsets.
    pub fn emit_evex_vmovdqu64_rm_disp32(
        &mut self,
        width: VecWidth,
        dst: PhysReg,
        base: PhysReg,
        disp: i32,
    ) {
        self.emit_evex_prefix_full(
            X86VecMap::Map0F,
            X86SsePrefix::Rep,
            width,
            true,
            dst.vec_ext(),
            0,
            u8::from(base.is_extended()),
            dst.vec_ext2(),
            0,
            0,
            0,
            0,
            false,
            false,
        );
        self.code.emit_u8(0x6F);
        self.emit_modrm_mem_disp(dst, base, disp, DispSize::Disp32);
    }

    /// Emit EVEX `VMOVDQU64 [base + disp32], src` with unscaled `disp32`.
    pub fn emit_evex_vmovdqu64_mr_disp32(
        &mut self,
        width: VecWidth,
        base: PhysReg,
        disp: i32,
        src: PhysReg,
    ) {
        self.emit_evex_prefix_full(
            X86VecMap::Map0F,
            X86SsePrefix::Rep,
            width,
            true,
            src.vec_ext(),
            0,
            u8::from(base.is_extended()),
            src.vec_ext2(),
            0,
            0,
            0,
            0,
            false,
            false,
        );
        self.code.emit_u8(0x7F);
        self.emit_modrm_mem_disp(src, base, disp, DispSize::Disp32);
    }
}
