//! Halfword and byte products and their accumulating forms.

use super::{OpcodeEmitter, Registers};
use crate::isa::hexagon::opcode::Opcode;
use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::OpKind;
use crate::smir::ir::types::{OpWidth, SrcOperand};

impl OpcodeEmitter<'_> {
    pub(super) fn halfword_multiply(&mut self) -> bool {
        let op = self.dop.opcode;
        let Registers {
            rs,
            rt,
            ru,
            rd_n,
            rx_n,
            rd,
            ..
        } = self.regs;
        match op {
            // M2 16x16 halfword multiply matrix (mpy / mpyu / mpyd / mpyud),
            // set / acc / nac, s0 / s1. NON-saturating, NON-rounding only.
            // signed, 32-bit result (Rd = Rs.H/L * Rt.H/L [:<<1])
            Opcode::M2_mpy_hh_s0 => self.mpy16(true, true, false, false, 0, false),
            Opcode::M2_mpy_hh_s1 => self.mpy16(true, true, false, true, 0, false),
            Opcode::M2_mpy_hl_s0 => self.mpy16(true, false, false, false, 0, false),
            Opcode::M2_mpy_hl_s1 => self.mpy16(true, false, false, true, 0, false),
            Opcode::M2_mpy_lh_s0 => self.mpy16(false, true, false, false, 0, false),
            Opcode::M2_mpy_lh_s1 => self.mpy16(false, true, false, true, 0, false),
            Opcode::M2_mpy_ll_s0 => self.mpy16(false, false, false, false, 0, false),
            Opcode::M2_mpy_ll_s1 => self.mpy16(false, false, false, true, 0, false),
            // signed acc/nac, 32-bit
            Opcode::M2_mpy_acc_hh_s0 => self.mpy16(true, true, false, false, 1, false),
            Opcode::M2_mpy_acc_hh_s1 => self.mpy16(true, true, false, true, 1, false),
            Opcode::M2_mpy_acc_hl_s0 => self.mpy16(true, false, false, false, 1, false),
            Opcode::M2_mpy_acc_hl_s1 => self.mpy16(true, false, false, true, 1, false),
            Opcode::M2_mpy_acc_lh_s0 => self.mpy16(false, true, false, false, 1, false),
            Opcode::M2_mpy_acc_lh_s1 => self.mpy16(false, true, false, true, 1, false),
            Opcode::M2_mpy_acc_ll_s0 => self.mpy16(false, false, false, false, 1, false),
            Opcode::M2_mpy_acc_ll_s1 => self.mpy16(false, false, false, true, 1, false),
            Opcode::M2_mpy_nac_hh_s0 => self.mpy16(true, true, false, false, 2, false),
            Opcode::M2_mpy_nac_hh_s1 => self.mpy16(true, true, false, true, 2, false),
            Opcode::M2_mpy_nac_hl_s0 => self.mpy16(true, false, false, false, 2, false),
            Opcode::M2_mpy_nac_hl_s1 => self.mpy16(true, false, false, true, 2, false),
            Opcode::M2_mpy_nac_lh_s0 => self.mpy16(false, true, false, false, 2, false),
            Opcode::M2_mpy_nac_lh_s1 => self.mpy16(false, true, false, true, 2, false),
            Opcode::M2_mpy_nac_ll_s0 => self.mpy16(false, false, false, false, 2, false),
            Opcode::M2_mpy_nac_ll_s1 => self.mpy16(false, false, false, true, 2, false),
            // unsigned, 32-bit result
            Opcode::M2_mpyu_hh_s0 => self.mpy16(true, true, true, false, 0, false),
            Opcode::M2_mpyu_hh_s1 => self.mpy16(true, true, true, true, 0, false),
            Opcode::M2_mpyu_hl_s0 => self.mpy16(true, false, true, false, 0, false),
            Opcode::M2_mpyu_hl_s1 => self.mpy16(true, false, true, true, 0, false),
            Opcode::M2_mpyu_lh_s0 => self.mpy16(false, true, true, false, 0, false),
            Opcode::M2_mpyu_lh_s1 => self.mpy16(false, true, true, true, 0, false),
            Opcode::M2_mpyu_ll_s0 => self.mpy16(false, false, true, false, 0, false),
            Opcode::M2_mpyu_ll_s1 => self.mpy16(false, false, true, true, 0, false),
            // unsigned acc/nac, 32-bit
            Opcode::M2_mpyu_acc_hh_s0 => self.mpy16(true, true, true, false, 1, false),
            Opcode::M2_mpyu_acc_hh_s1 => self.mpy16(true, true, true, true, 1, false),
            Opcode::M2_mpyu_acc_hl_s0 => self.mpy16(true, false, true, false, 1, false),
            Opcode::M2_mpyu_acc_hl_s1 => self.mpy16(true, false, true, true, 1, false),
            Opcode::M2_mpyu_acc_lh_s0 => self.mpy16(false, true, true, false, 1, false),
            Opcode::M2_mpyu_acc_lh_s1 => self.mpy16(false, true, true, true, 1, false),
            Opcode::M2_mpyu_acc_ll_s0 => self.mpy16(false, false, true, false, 1, false),
            Opcode::M2_mpyu_acc_ll_s1 => self.mpy16(false, false, true, true, 1, false),
            Opcode::M2_mpyu_nac_hh_s0 => self.mpy16(true, true, true, false, 2, false),
            Opcode::M2_mpyu_nac_hh_s1 => self.mpy16(true, true, true, true, 2, false),
            Opcode::M2_mpyu_nac_hl_s0 => self.mpy16(true, false, true, false, 2, false),
            Opcode::M2_mpyu_nac_hl_s1 => self.mpy16(true, false, true, true, 2, false),
            Opcode::M2_mpyu_nac_lh_s0 => self.mpy16(false, true, true, false, 2, false),
            Opcode::M2_mpyu_nac_lh_s1 => self.mpy16(false, true, true, true, 2, false),
            Opcode::M2_mpyu_nac_ll_s0 => self.mpy16(false, false, true, false, 2, false),
            Opcode::M2_mpyu_nac_ll_s1 => self.mpy16(false, false, true, true, 2, false),
            // signed, 64-bit pair result (mpyd)
            Opcode::M2_mpyd_hh_s0 => self.mpy16(true, true, false, false, 0, true),
            Opcode::M2_mpyd_hh_s1 => self.mpy16(true, true, false, true, 0, true),
            Opcode::M2_mpyd_hl_s0 => self.mpy16(true, false, false, false, 0, true),
            Opcode::M2_mpyd_hl_s1 => self.mpy16(true, false, false, true, 0, true),
            Opcode::M2_mpyd_lh_s0 => self.mpy16(false, true, false, false, 0, true),
            Opcode::M2_mpyd_lh_s1 => self.mpy16(false, true, false, true, 0, true),
            Opcode::M2_mpyd_ll_s0 => self.mpy16(false, false, false, false, 0, true),
            Opcode::M2_mpyd_ll_s1 => self.mpy16(false, false, false, true, 0, true),
            Opcode::M2_mpyd_acc_hh_s0 => self.mpy16(true, true, false, false, 1, true),
            Opcode::M2_mpyd_acc_hh_s1 => self.mpy16(true, true, false, true, 1, true),
            Opcode::M2_mpyd_acc_hl_s0 => self.mpy16(true, false, false, false, 1, true),
            Opcode::M2_mpyd_acc_hl_s1 => self.mpy16(true, false, false, true, 1, true),
            Opcode::M2_mpyd_acc_lh_s0 => self.mpy16(false, true, false, false, 1, true),
            Opcode::M2_mpyd_acc_lh_s1 => self.mpy16(false, true, false, true, 1, true),
            Opcode::M2_mpyd_acc_ll_s0 => self.mpy16(false, false, false, false, 1, true),
            Opcode::M2_mpyd_acc_ll_s1 => self.mpy16(false, false, false, true, 1, true),
            Opcode::M2_mpyd_nac_hh_s0 => self.mpy16(true, true, false, false, 2, true),
            Opcode::M2_mpyd_nac_hh_s1 => self.mpy16(true, true, false, true, 2, true),
            Opcode::M2_mpyd_nac_hl_s0 => self.mpy16(true, false, false, false, 2, true),
            Opcode::M2_mpyd_nac_hl_s1 => self.mpy16(true, false, false, true, 2, true),
            Opcode::M2_mpyd_nac_lh_s0 => self.mpy16(false, true, false, false, 2, true),
            Opcode::M2_mpyd_nac_lh_s1 => self.mpy16(false, true, false, true, 2, true),
            Opcode::M2_mpyd_nac_ll_s0 => self.mpy16(false, false, false, false, 2, true),
            Opcode::M2_mpyd_nac_ll_s1 => self.mpy16(false, false, false, true, 2, true),
            // unsigned, 64-bit pair result (mpyud)
            Opcode::M2_mpyud_hh_s0 => self.mpy16(true, true, true, false, 0, true),
            Opcode::M2_mpyud_hh_s1 => self.mpy16(true, true, true, true, 0, true),
            Opcode::M2_mpyud_hl_s0 => self.mpy16(true, false, true, false, 0, true),
            Opcode::M2_mpyud_hl_s1 => self.mpy16(true, false, true, true, 0, true),
            Opcode::M2_mpyud_lh_s0 => self.mpy16(false, true, true, false, 0, true),
            Opcode::M2_mpyud_lh_s1 => self.mpy16(false, true, true, true, 0, true),
            Opcode::M2_mpyud_ll_s0 => self.mpy16(false, false, true, false, 0, true),
            Opcode::M2_mpyud_ll_s1 => self.mpy16(false, false, true, true, 0, true),
            Opcode::M2_mpyud_acc_hh_s0 => self.mpy16(true, true, true, false, 1, true),
            Opcode::M2_mpyud_acc_hh_s1 => self.mpy16(true, true, true, true, 1, true),
            Opcode::M2_mpyud_acc_hl_s0 => self.mpy16(true, false, true, false, 1, true),
            Opcode::M2_mpyud_acc_hl_s1 => self.mpy16(true, false, true, true, 1, true),
            Opcode::M2_mpyud_acc_lh_s0 => self.mpy16(false, true, true, false, 1, true),
            Opcode::M2_mpyud_acc_lh_s1 => self.mpy16(false, true, true, true, 1, true),
            Opcode::M2_mpyud_acc_ll_s0 => self.mpy16(false, false, true, false, 1, true),
            Opcode::M2_mpyud_acc_ll_s1 => self.mpy16(false, false, true, true, 1, true),
            Opcode::M2_mpyud_nac_hh_s0 => self.mpy16(true, true, true, false, 2, true),
            Opcode::M2_mpyud_nac_hh_s1 => self.mpy16(true, true, true, true, 2, true),
            Opcode::M2_mpyud_nac_hl_s0 => self.mpy16(true, false, true, false, 2, true),
            Opcode::M2_mpyud_nac_hl_s1 => self.mpy16(true, false, true, true, 2, true),
            Opcode::M2_mpyud_nac_lh_s0 => self.mpy16(false, true, true, false, 2, true),
            Opcode::M2_mpyud_nac_lh_s1 => self.mpy16(false, true, true, true, 2, true),
            Opcode::M2_mpyud_nac_ll_s0 => self.mpy16(false, false, true, false, 2, true),
            Opcode::M2_mpyud_nac_ll_s1 => self.mpy16(false, false, true, true, 2, true),

            // M2_mpy* 16x16 saturating / rounding matrix
            //   :sat        -> sat_n(prod[<<1], 32)              (OVF)
            //   :rnd        -> prod[<<1] + 0x8000                (no sat)
            //   :rnd:sat    -> sat_n(prod[<<1] + 0x8000, 32)     (OVF)
            //   :sat:acc    -> sat_n((s32 Rx) + prod[<<1], 32)   (OVF)
            //   :sat:nac    -> sat_n((s32 Rx) - prod[<<1], 32)   (OVF)
            // self.mpy16_sr($sh, $th, $s1, $acc, $rnd, $sat, $wide).
            // :sat (Set)
            Opcode::M2_mpy_sat_hh_s0 => self.mpy16_sr(true, true, false, 0, false, true, false),
            Opcode::M2_mpy_sat_hh_s1 => self.mpy16_sr(true, true, true, 0, false, true, false),
            Opcode::M2_mpy_sat_hl_s0 => self.mpy16_sr(true, false, false, 0, false, true, false),
            Opcode::M2_mpy_sat_hl_s1 => self.mpy16_sr(true, false, true, 0, false, true, false),
            Opcode::M2_mpy_sat_lh_s0 => self.mpy16_sr(false, true, false, 0, false, true, false),
            Opcode::M2_mpy_sat_lh_s1 => self.mpy16_sr(false, true, true, 0, false, true, false),
            Opcode::M2_mpy_sat_ll_s0 => self.mpy16_sr(false, false, false, 0, false, true, false),
            Opcode::M2_mpy_sat_ll_s1 => self.mpy16_sr(false, false, true, 0, false, true, false),
            // :rnd (Set, no sat -> NO OVF)
            Opcode::M2_mpy_rnd_hh_s0 => self.mpy16_sr(true, true, false, 0, true, false, false),
            Opcode::M2_mpy_rnd_hh_s1 => self.mpy16_sr(true, true, true, 0, true, false, false),
            Opcode::M2_mpy_rnd_hl_s0 => self.mpy16_sr(true, false, false, 0, true, false, false),
            Opcode::M2_mpy_rnd_hl_s1 => self.mpy16_sr(true, false, true, 0, true, false, false),
            Opcode::M2_mpy_rnd_lh_s0 => self.mpy16_sr(false, true, false, 0, true, false, false),
            Opcode::M2_mpy_rnd_lh_s1 => self.mpy16_sr(false, true, true, 0, true, false, false),
            Opcode::M2_mpy_rnd_ll_s0 => self.mpy16_sr(false, false, false, 0, true, false, false),
            Opcode::M2_mpy_rnd_ll_s1 => self.mpy16_sr(false, false, true, 0, true, false, false),
            // :rnd:sat (Set)
            Opcode::M2_mpy_sat_rnd_hh_s0 => self.mpy16_sr(true, true, false, 0, true, true, false),
            Opcode::M2_mpy_sat_rnd_hh_s1 => self.mpy16_sr(true, true, true, 0, true, true, false),
            Opcode::M2_mpy_sat_rnd_hl_s0 => self.mpy16_sr(true, false, false, 0, true, true, false),
            Opcode::M2_mpy_sat_rnd_hl_s1 => self.mpy16_sr(true, false, true, 0, true, true, false),
            Opcode::M2_mpy_sat_rnd_lh_s0 => self.mpy16_sr(false, true, false, 0, true, true, false),
            Opcode::M2_mpy_sat_rnd_lh_s1 => self.mpy16_sr(false, true, true, 0, true, true, false),
            Opcode::M2_mpy_sat_rnd_ll_s0 => {
                self.mpy16_sr(false, false, false, 0, true, true, false)
            }
            Opcode::M2_mpy_sat_rnd_ll_s1 => self.mpy16_sr(false, false, true, 0, true, true, false),
            // :sat:acc (Rx +=)
            Opcode::M2_mpy_acc_sat_hh_s0 => self.mpy16_sr(true, true, false, 1, false, true, false),
            Opcode::M2_mpy_acc_sat_hh_s1 => self.mpy16_sr(true, true, true, 1, false, true, false),
            Opcode::M2_mpy_acc_sat_hl_s0 => {
                self.mpy16_sr(true, false, false, 1, false, true, false)
            }
            Opcode::M2_mpy_acc_sat_hl_s1 => self.mpy16_sr(true, false, true, 1, false, true, false),
            Opcode::M2_mpy_acc_sat_lh_s0 => {
                self.mpy16_sr(false, true, false, 1, false, true, false)
            }
            Opcode::M2_mpy_acc_sat_lh_s1 => self.mpy16_sr(false, true, true, 1, false, true, false),
            Opcode::M2_mpy_acc_sat_ll_s0 => {
                self.mpy16_sr(false, false, false, 1, false, true, false)
            }
            Opcode::M2_mpy_acc_sat_ll_s1 => {
                self.mpy16_sr(false, false, true, 1, false, true, false)
            }
            // :sat:nac (Rx -=)
            Opcode::M2_mpy_nac_sat_hh_s0 => self.mpy16_sr(true, true, false, 2, false, true, false),
            Opcode::M2_mpy_nac_sat_hh_s1 => self.mpy16_sr(true, true, true, 2, false, true, false),
            Opcode::M2_mpy_nac_sat_hl_s0 => {
                self.mpy16_sr(true, false, false, 2, false, true, false)
            }
            Opcode::M2_mpy_nac_sat_hl_s1 => self.mpy16_sr(true, false, true, 2, false, true, false),
            Opcode::M2_mpy_nac_sat_lh_s0 => {
                self.mpy16_sr(false, true, false, 2, false, true, false)
            }
            Opcode::M2_mpy_nac_sat_lh_s1 => self.mpy16_sr(false, true, true, 2, false, true, false),
            Opcode::M2_mpy_nac_sat_ll_s0 => {
                self.mpy16_sr(false, false, false, 2, false, true, false)
            }
            Opcode::M2_mpy_nac_sat_ll_s1 => {
                self.mpy16_sr(false, false, true, 2, false, true, false)
            }
            // mpyd :rnd (wide, Set, no sat)
            Opcode::M2_mpyd_rnd_hh_s0 => self.mpy16_sr(true, true, false, 0, true, false, true),
            Opcode::M2_mpyd_rnd_hh_s1 => self.mpy16_sr(true, true, true, 0, true, false, true),
            Opcode::M2_mpyd_rnd_hl_s0 => self.mpy16_sr(true, false, false, 0, true, false, true),
            Opcode::M2_mpyd_rnd_hl_s1 => self.mpy16_sr(true, false, true, 0, true, false, true),
            Opcode::M2_mpyd_rnd_lh_s0 => self.mpy16_sr(false, true, false, 0, true, false, true),
            Opcode::M2_mpyd_rnd_lh_s1 => self.mpy16_sr(false, true, true, 0, true, false, true),
            Opcode::M2_mpyd_rnd_ll_s0 => self.mpy16_sr(false, false, false, 0, true, false, true),
            Opcode::M2_mpyd_rnd_ll_s1 => self.mpy16_sr(false, false, true, 0, true, false, true),

            // SIMD 2x(16x16) -> 2x32 halfword multiply (vmpy2s / vmac2)
            //   self.vmpy2($uns, $s1, $acc, $sat).  Lane0 -> R(even), lane1 -> R(odd).
            // Rdd = vmpyh(Rs,Rt):sat / :<<1:sat  (signed*signed).
            Opcode::M2_vmpy2s_s0 => self.vmpy2(false, false, false, true),
            Opcode::M2_vmpy2s_s1 => self.vmpy2(false, true, false, true),
            // Rdd = vmpyhsu(Rs,Rt):sat / :<<1:sat  (signed*unsigned).
            Opcode::M2_vmpy2su_s0 => self.vmpy2(true, false, false, true),
            Opcode::M2_vmpy2su_s1 => self.vmpy2(true, true, false, true),
            // Rxx += vmpyh(Rs,Rt)        (no sat).
            Opcode::M2_vmac2 => self.vmpy2(false, false, true, false),
            // Rxx += vmpyh(Rs,Rt):sat / :<<1:sat.
            Opcode::M2_vmac2s_s0 => self.vmpy2(false, false, true, true),
            Opcode::M2_vmac2s_s1 => self.vmpy2(false, true, true, true),
            // Rxx += vmpyhsu(Rs,Rt):sat / :<<1:sat.
            Opcode::M2_vmac2su_s0 => self.vmpy2(true, false, true, true),
            Opcode::M2_vmac2su_s1 => self.vmpy2(true, true, true, true),
            // Rd = vmpyh(Rs,Rt):rnd:sat / :<<1:rnd:sat  (packed-halfword result).
            Opcode::M2_vmpy2s_s0pack => self.vmpy2_pack(false),
            Opcode::M2_vmpy2s_s1pack => self.vmpy2_pack(true),

            // vmpy2es / vmac2es: even-halfword 16x16 -> 2x32 (from Rss/Rtt pairs)
            //   w0 = sat32(mpy16ss(Rss.h0, Rtt.h0)[<<1]); w1 = sat32(.. h2 .. h2)
            //   _es (vmac2es, no sat): wN = accN + mpy16ss(..) (truncated, no OVF)
            Opcode::M2_vmpy2es_s0
            | Opcode::M2_vmpy2es_s1
            | Opcode::M2_vmac2es
            | Opcode::M2_vmac2es_s0
            | Opcode::M2_vmac2es_s1 => {
                let s1 = matches!(op, Opcode::M2_vmpy2es_s1 | Opcode::M2_vmac2es_s1);
                let acc = matches!(
                    op,
                    Opcode::M2_vmac2es | Opcode::M2_vmac2es_s0 | Opcode::M2_vmac2es_s1
                );
                // M2_vmac2es (the bare form) does NOT saturate -> no OVF.
                let sat = !matches!(op, Opcode::M2_vmac2es);
                let base = if acc { rx_n } else { rd_n } & !1;
                // even halves are lanes 0 and 2 of the pairs.
                let lanes = [0u8, 2u8];
                let mut results = Vec::with_capacity(2);
                for &half in lanes.iter() {
                    let prod = self.pair_mpy16_w64(half, half, s1);
                    let val = if acc {
                        let a = self.ctx.alloc_vreg();
                        self.emit(OpKind::SignExtend {
                            dst: a,
                            src: self.lifter.hex_reg(base + (half / 2)),
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        self.add_w64(a, prod)
                    } else {
                        prod
                    };
                    let r = if sat { self.sat32_w64(val) } else { val };
                    results.push(r);
                }
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base),
                    src: SrcOperand::Reg(results[0]),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base + 1),
                    src: SrcOperand::Reg(results[1]),
                    width: OpWidth::W32,
                });
            }

            // vdmpys / vdmacs: dual-multiply (sum of two half-products per word)
            //   w0 = sat32( mpy(h0,h0) + mpy(h1,h1) [each <<1] [+ acc0] )
            //   w1 = sat32( mpy(h2,h2) + mpy(h3,h3) [each <<1] [+ acc1] )
            Opcode::M2_vdmpys_s0
            | Opcode::M2_vdmpys_s1
            | Opcode::M2_vdmacs_s0
            | Opcode::M2_vdmacs_s1 => {
                let s1 = matches!(op, Opcode::M2_vdmpys_s1 | Opcode::M2_vdmacs_s1);
                let acc = matches!(op, Opcode::M2_vdmacs_s0 | Opcode::M2_vdmacs_s1);
                let base = if acc { rx_n } else { rd_n } & !1;
                // word w sums half-pair (2w, 2w+1).
                let halfpairs = [(0u8, 1u8), (2u8, 3u8)];
                let mut results = Vec::with_capacity(2);
                for (w, &(ha, hb)) in halfpairs.iter().enumerate() {
                    let p0 = self.pair_mpy16_w64(ha, ha, s1);
                    let p1 = self.pair_mpy16_w64(hb, hb, s1);
                    let mut sum = self.add_w64(p0, p1);
                    if acc {
                        let a = self.ctx.alloc_vreg();
                        self.emit(OpKind::SignExtend {
                            dst: a,
                            src: self.lifter.hex_reg(base + w as u8),
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        sum = self.add_w64(a, sum);
                    }
                    results.push(self.sat32_w64(sum));
                }
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base),
                    src: SrcOperand::Reg(results[0]),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base + 1),
                    src: SrcOperand::Reg(results[1]),
                    width: OpWidth::W32,
                });
            }

            // vdmpyrs: dual-multiply, round, sat, pack high halves into Rd.
            //   sN = sat32( mpy(h2N,h2N) + mpy(h2N+1,h2N+1) [<<1] + 0x8000 );
            //   Rd.halfN = sN[31:16].
            Opcode::M2_vdmpyrs_s0 | Opcode::M2_vdmpyrs_s1 => {
                let s1 = matches!(op, Opcode::M2_vdmpyrs_s1);
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: r,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                let halfpairs = [(0u8, 1u8), (2u8, 3u8)];
                for (w, &(ha, hb)) in halfpairs.iter().enumerate() {
                    let p0 = self.pair_mpy16_w64(ha, ha, s1);
                    let p1 = self.pair_mpy16_w64(hb, hb, s1);
                    let sum = self.add_w64(p0, p1);
                    let rnd = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: rnd,
                        src1: sum,
                        src2: SrcOperand::Imm(0x8000),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let sat = self.sat32_w64(rnd);
                    let hi16 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: hi16,
                        src: sat,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Bfi {
                        dst: r,
                        dst_in: r,
                        src: hi16,
                        lsb: (w as u8) * 16,
                        width_bits: 16,
                        op_width: OpWidth::W32,
                    });
                }
                self.set_r(r);
            }

            // M5 byte-vector multiplies (vmpyb / vdmpyb / vrmpyb)
            // Rdd = 4x (byte 8x8 -> halfword), no sat. Sources are Rs/Rt words;
            // lane i = byte i of Rs/Rt; result halfword i = product[15:0].
            //   _bsu: Rs signed byte, Rt unsigned byte; _buu: both unsigned.
            //   _mac forms add the old halfword lane (no sat).
            Opcode::M5_vmpybuu | Opcode::M5_vmpybsu | Opcode::M5_vmacbuu | Opcode::M5_vmacbsu => {
                let s_uns = matches!(op, Opcode::M5_vmpybuu | Opcode::M5_vmacbuu);
                let acc = matches!(op, Opcode::M5_vmacbuu | Opcode::M5_vmacbsu);
                let base = if acc { rx_n } else { rd_n } & !1;
                // result is a 64-bit pair of 4 halfwords: lanes 0,1 in R(base),
                // lanes 2,3 in R(base+1).
                let mut packed = [
                    {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::Mov {
                            dst: z,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W32,
                        });
                        z
                    },
                    {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::Mov {
                            dst: z,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W32,
                        });
                        z
                    },
                ];
                for i in 0u8..4 {
                    let a = self.byte_w64(rs, i, s_uns);
                    let b = self.byte_w64(rt, i, true);
                    let prod = self.byte_mpy_w64(a, b);
                    let val = if acc {
                        // old halfword lane i, sign-extended (sem uses get_half).
                        let lane_reg = self.lifter.hex_reg(base + (i / 2));
                        let h = self.half_ext(lane_reg, i % 2 == 1, false);
                        let hw = self.ctx.alloc_vreg();
                        self.emit(OpKind::SignExtend {
                            dst: hw,
                            src: h,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        self.add_w64(hw, prod)
                    } else {
                        prod
                    };
                    // truncate to 16 bits into the destination half lane.
                    let lo = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: lo,
                        src: SrcOperand::Reg(val),
                        width: OpWidth::W32,
                    });
                    let wi = (i / 2) as usize;
                    self.emit(OpKind::Bfi {
                        dst: packed[wi],
                        dst_in: packed[wi],
                        src: lo,
                        lsb: (i % 2) * 16,
                        width_bits: 16,
                        op_width: OpWidth::W32,
                    });
                }
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base),
                    src: SrcOperand::Reg(packed[0]),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base + 1),
                    src: SrcOperand::Reg(packed[1]),
                    width: OpWidth::W32,
                });
            }

            // Rdd = vdmpybsu(Rss,Rtt)[:sat]: per halfword lane i,
            //   h = sat16( mpy(Rss.b[2i], Rtt.b[2i]) + mpy(Rss.b[2i+1], Rtt.b[2i+1]) )
            //   [+ old halfword lane i for the _mac form] — Rss byte signed,
            //   Rtt byte unsigned. 4 lanes -> the Rdd pair.
            Opcode::M5_vdmpybsu | Opcode::M5_vdmacbsu => {
                let acc = matches!(op, Opcode::M5_vdmacbsu);
                let base = if acc { rx_n } else { rd_n } & !1;
                let mut packed = [
                    {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::Mov {
                            dst: z,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W32,
                        });
                        z
                    },
                    {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::Mov {
                            dst: z,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W32,
                        });
                        z
                    },
                ];
                for i in 0u8..4 {
                    let a0 = self.pair_byte_w64(self.field(b's'), 2 * i, false);
                    let b0 = self.pair_byte_w64(self.field(b't'), 2 * i, true);
                    let a1 = self.pair_byte_w64(self.field(b's'), 2 * i + 1, false);
                    let b1 = self.pair_byte_w64(self.field(b't'), 2 * i + 1, true);
                    let p0 = self.byte_mpy_w64(a0, b0);
                    let p1 = self.byte_mpy_w64(a1, b1);
                    let mut sum = self.add_w64(p0, p1);
                    if acc {
                        let lane_reg = self.lifter.hex_reg(base + (i / 2));
                        let h = self.half_ext(lane_reg, i % 2 == 1, false);
                        let hw = self.ctx.alloc_vreg();
                        self.emit(OpKind::SignExtend {
                            dst: hw,
                            src: h,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        sum = self.add_w64(hw, sum);
                    }
                    // sat_n(.,16) with sticky OVF.
                    let sat = self.ctx.alloc_vreg();
                    self.emit(OpKind::SatN {
                        dst: sat,
                        src: SrcOperand::Reg(sum),
                        sat_bits: 16,
                        signed: true,
                        set_ovf: true,
                        width: OpWidth::W64,
                    });
                    let wi = (i / 2) as usize;
                    self.emit(OpKind::Bfi {
                        dst: packed[wi],
                        dst_in: packed[wi],
                        src: sat,
                        lsb: (i % 2) * 16,
                        width_bits: 16,
                        op_width: OpWidth::W32,
                    });
                }
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base),
                    src: SrcOperand::Reg(packed[0]),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base + 1),
                    src: SrcOperand::Reg(packed[1]),
                    width: OpWidth::W32,
                });
            }

            // Rdd = vrmpyb{u,s}u(Rss,Rtt)[+acc]: word lane w = sum over 4 bytes of
            //   mpy(Rss.b[4w+i], Rtt.b[4w+i]); no sat. _bsu: Rss signed bytes,
            //   Rtt unsigned; _buu: both unsigned. _mac adds the old word lane.
            Opcode::M5_vrmpybuu
            | Opcode::M5_vrmpybsu
            | Opcode::M5_vrmacbuu
            | Opcode::M5_vrmacbsu => {
                let s_uns = matches!(op, Opcode::M5_vrmpybuu | Opcode::M5_vrmacbuu);
                let acc = matches!(op, Opcode::M5_vrmacbuu | Opcode::M5_vrmacbsu);
                let base = if acc { rx_n } else { rd_n } & !1;
                for w in 0u8..2 {
                    let mut sum = if acc {
                        let a = self.ctx.alloc_vreg();
                        self.emit(OpKind::SignExtend {
                            dst: a,
                            src: self.lifter.hex_reg(base + w),
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        a
                    } else {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::Mov {
                            dst: z,
                            src: SrcOperand::Imm(0),
                            width: OpWidth::W64,
                        });
                        z
                    };
                    for i in 0u8..4 {
                        let bi = 4 * w + i;
                        let a = self.pair_byte_w64(self.field(b's'), bi, s_uns);
                        let b = self.pair_byte_w64(self.field(b't'), bi, true);
                        let prod = self.byte_mpy_w64(a, b);
                        sum = self.add_w64(sum, prod);
                    }
                    // store low 32 (no sat; word lane truncation).
                    self.emit(OpKind::Mov {
                        dst: self.lifter.hex_reg(base + w),
                        src: SrcOperand::Reg(sum),
                        width: OpWidth::W32,
                    });
                }
            }

            // Complex halfword multiply (cmpys / cmacs / cnacs [+ conjugate])
            //   Per the sem (mpy.rs): the result pair's WORD1 is the imaginary
            //   part, WORD0 the real part. Each is sat_n(..,32) of:
            //     imag = [acc.w1 (+/-)] (Rs.H*Rt.L  (+/-) Rs.L*Rt.H)[<<1]
            //     real = [acc.w0 (+/-)] (Rs.L*Rt.L  (-/+) Rs.H*Rt.H)[<<1]
            //   conjugate (`*` / `..sc`) flips the inner sign (imag `-`, real `+`);
            //   `cnac` subtracts the product-bundle from the accumulator instead
            //   of adding. cmpys uses acc=0, add. All `:sat` -> SatN set_ovf.
            Opcode::M2_cmpys_s0
            | Opcode::M2_cmpys_s1
            | Opcode::M2_cmpysc_s0
            | Opcode::M2_cmpysc_s1
            | Opcode::M2_cmacs_s0
            | Opcode::M2_cmacs_s1
            | Opcode::M2_cmacsc_s0
            | Opcode::M2_cmacsc_s1
            | Opcode::M2_cnacs_s0
            | Opcode::M2_cnacs_s1
            | Opcode::M2_cnacsc_s0
            | Opcode::M2_cnacsc_s1 => {
                let s1 = matches!(
                    op,
                    Opcode::M2_cmpys_s1
                        | Opcode::M2_cmpysc_s1
                        | Opcode::M2_cmacs_s1
                        | Opcode::M2_cmacsc_s1
                        | Opcode::M2_cnacs_s1
                        | Opcode::M2_cnacsc_s1
                );
                let conj = matches!(
                    op,
                    Opcode::M2_cmpysc_s0
                        | Opcode::M2_cmpysc_s1
                        | Opcode::M2_cmacsc_s0
                        | Opcode::M2_cmacsc_s1
                        | Opcode::M2_cnacsc_s0
                        | Opcode::M2_cnacsc_s1
                );
                let acc = matches!(
                    op,
                    Opcode::M2_cmacs_s0
                        | Opcode::M2_cmacs_s1
                        | Opcode::M2_cmacsc_s0
                        | Opcode::M2_cmacsc_s1
                        | Opcode::M2_cnacs_s0
                        | Opcode::M2_cnacs_s1
                        | Opcode::M2_cnacsc_s0
                        | Opcode::M2_cnacsc_s1
                );
                let nac = matches!(
                    op,
                    Opcode::M2_cnacs_s0
                        | Opcode::M2_cnacs_s1
                        | Opcode::M2_cnacsc_s0
                        | Opcode::M2_cnacsc_s1
                );
                let base = if acc { rx_n } else { rd_n } & !1;
                // imag product-bundle: Rs.H*Rt.L (+/-) Rs.L*Rt.H.
                let i_hl = self.cmpy_prod16(true, false, s1); // Rs.H * Rt.L
                let i_lh = self.cmpy_prod16(false, true, s1); // Rs.L * Rt.H
                let imag = if conj {
                    self.sub_w64(i_hl, i_lh)
                } else {
                    self.add_w64(i_hl, i_lh)
                };
                // real product-bundle: Rs.L*Rt.L (-/+) Rs.H*Rt.H.
                let r_ll = self.cmpy_prod16(false, false, s1); // Rs.L * Rt.L
                let r_hh = self.cmpy_prod16(true, true, s1); // Rs.H * Rt.H
                let real = if conj {
                    self.add_w64(r_ll, r_hh)
                } else {
                    self.sub_w64(r_ll, r_hh)
                };
                let (w1_val, w0_val) = if acc {
                    let a1 = self.word_se_w64(self.lifter.hex_reg(base + 1));
                    let a0 = self.word_se_w64(self.lifter.hex_reg(base));
                    if nac {
                        (self.sub_w64(a1, imag), self.sub_w64(a0, real))
                    } else {
                        (self.add_w64(a1, imag), self.add_w64(a0, real))
                    }
                } else {
                    (imag, real)
                };
                let w1 = self.sat32_w64(w1_val);
                let w0 = self.sat32_w64(w0_val);
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base),
                    src: SrcOperand::Reg(w0),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(base + 1),
                    src: SrcOperand::Reg(w1),
                    width: OpWidth::W32,
                });
            }

            // cmpyrs / cmpyrsc: complex halfword multiply, round, sat, pack the
            // HIGH halves of each sat32 result into a single Rd.
            //   h1 = sat32( (Rs.H*Rt.L (+/-) Rs.L*Rt.H)[<<1] + 0x8000 );  // imag
            //   h0 = sat32( (Rs.L*Rt.L (-/+) Rs.H*Rt.H)[<<1] + 0x8000 );  // real
            //   Rd.half1 = h1[31:16];  Rd.half0 = h0[31:16].
            Opcode::M2_cmpyrs_s0
            | Opcode::M2_cmpyrs_s1
            | Opcode::M2_cmpyrsc_s0
            | Opcode::M2_cmpyrsc_s1 => {
                let s1 = matches!(op, Opcode::M2_cmpyrs_s1 | Opcode::M2_cmpyrsc_s1);
                let conj = matches!(op, Opcode::M2_cmpyrsc_s0 | Opcode::M2_cmpyrsc_s1);
                // imag (-> Rd.half1) and real (-> Rd.half0).
                let i_hl = self.cmpy_prod16(true, false, s1);
                let i_lh = self.cmpy_prod16(false, true, s1);
                let imag = if conj {
                    self.sub_w64(i_hl, i_lh)
                } else {
                    self.add_w64(i_hl, i_lh)
                };
                let r_ll = self.cmpy_prod16(false, false, s1);
                let r_hh = self.cmpy_prod16(true, true, s1);
                let real = if conj {
                    self.add_w64(r_ll, r_hh)
                } else {
                    self.sub_w64(r_ll, r_hh)
                };
                let r = self.ctx.alloc_vreg();
                self.emit(OpKind::Mov {
                    dst: r,
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
                for (lane, val) in [(0u8, real), (1u8, imag)] {
                    let rnd = self.ctx.alloc_vreg();
                    self.emit(OpKind::Add {
                        dst: rnd,
                        src1: val,
                        src2: SrcOperand::Imm(0x8000),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let sat = self.sat32_w64(rnd);
                    let hi16 = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shr {
                        dst: hi16,
                        src: sat,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    self.emit(OpKind::Bfi {
                        dst: r,
                        dst_in: r,
                        src: hi16,
                        lsb: lane * 16,
                        width_bits: 16,
                        op_width: OpWidth::W32,
                    });
                }
                self.set_r(r);
            }

            // M4_cmpyi_wh / M4_cmpyr_wh [+ conjugate _whc]: complex 32x16 multiply
            // with :<<1:rnd:sat, single Rd. Products are 32x16 (fit i64). Per sem:
            //   cmpyi_wh  (imag):  sat32( (Rss.w0*Rt.h1 + Rss.w1*Rt.h0 + 0x4000) >> 15 )
            //   cmpyi_whc (imag*): sat32( (Rss.w1*Rt.h0 - Rss.w0*Rt.h1 + 0x4000) >> 15 )
            //   cmpyr_wh  (real):  sat32( (Rss.w0*Rt.h0 - Rss.w1*Rt.h1 + 0x4000) >> 15 )
            //   cmpyr_whc (real*): sat32( (Rss.w0*Rt.h0 + Rss.w1*Rt.h1 + 0x4000) >> 15 )
            Opcode::M4_cmpyi_wh
            | Opcode::M4_cmpyi_whc
            | Opcode::M4_cmpyr_wh
            | Opcode::M4_cmpyr_whc => {
                let sbase = self.field(b's');
                let sum = match op {
                    Opcode::M4_cmpyi_wh => {
                        let a = self.mpy3216_w64(sbase, 0, true); // w0 * Rt.h1
                        let b = self.mpy3216_w64(sbase, 1, false); // w1 * Rt.h0
                        self.add_w64(a, b)
                    }
                    Opcode::M4_cmpyi_whc => {
                        let a = self.mpy3216_w64(sbase, 1, false); // w1 * Rt.h0
                        let b = self.mpy3216_w64(sbase, 0, true); // w0 * Rt.h1
                        self.sub_w64(a, b)
                    }
                    Opcode::M4_cmpyr_wh => {
                        let a = self.mpy3216_w64(sbase, 0, false); // w0 * Rt.h0
                        let b = self.mpy3216_w64(sbase, 1, true); // w1 * Rt.h1
                        self.sub_w64(a, b)
                    }
                    // M4_cmpyr_whc
                    _ => {
                        let a = self.mpy3216_w64(sbase, 0, false); // w0 * Rt.h0
                        let b = self.mpy3216_w64(sbase, 1, true); // w1 * Rt.h1
                        self.add_w64(a, b)
                    }
                };
                let rnd = self.ctx.alloc_vreg();
                self.emit(OpKind::Add {
                    dst: rnd,
                    src1: sum,
                    src2: SrcOperand::Imm(0x4000),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let sh = self.ctx.alloc_vreg();
                self.emit(OpKind::Sar {
                    dst: sh,
                    src: rnd,
                    amount: SrcOperand::Imm(15),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                let sat = self.sat32_w64(sh);
                self.set_r(sat);
            }

            // Wide matrix 32x16 even/odd multiply (mmpy / mmac), pair result.
            //   even (vmpyweh / mmpyl): word w uses Rss.w[w], Rtt.h[2w]
            //   odd  (vmpywoh / mmpyh): word w uses Rss.w[w], Rtt.h[2w+1]
            // Per lane: w = sat32( [acc.w (+)] (prod[<<1] [+0x8000 rnd]) >> 16 ).
            // Products are 32x16 (fit i64). `_s`/`_rs` -> sat/rnd+sat; `mmac` adds
            // the OLD word lane (sign-extended s32). signed (`weh/woh`) vs
            // signed*unsigned (`weuh/wouh`).
            Opcode::M2_mmpyl_s0
            | Opcode::M2_mmpyl_s1
            | Opcode::M2_mmpyl_rs0
            | Opcode::M2_mmpyl_rs1
            | Opcode::M2_mmpyh_s0
            | Opcode::M2_mmpyh_s1
            | Opcode::M2_mmpyh_rs0
            | Opcode::M2_mmpyh_rs1
            | Opcode::M2_mmacls_s0
            | Opcode::M2_mmacls_s1
            | Opcode::M2_mmacls_rs0
            | Opcode::M2_mmacls_rs1
            | Opcode::M2_mmachs_s0
            | Opcode::M2_mmachs_s1
            | Opcode::M2_mmachs_rs0
            | Opcode::M2_mmachs_rs1
            | Opcode::M2_mmpyul_s0
            | Opcode::M2_mmpyul_s1
            | Opcode::M2_mmpyul_rs0
            | Opcode::M2_mmpyul_rs1
            | Opcode::M2_mmpyuh_s0
            | Opcode::M2_mmpyuh_s1
            | Opcode::M2_mmpyuh_rs0
            | Opcode::M2_mmpyuh_rs1
            | Opcode::M2_mmaculs_s0
            | Opcode::M2_mmaculs_s1
            | Opcode::M2_mmaculs_rs0
            | Opcode::M2_mmaculs_rs1
            | Opcode::M2_mmacuhs_s0
            | Opcode::M2_mmacuhs_s1
            | Opcode::M2_mmacuhs_rs0
            | Opcode::M2_mmacuhs_rs1 => {
                use Opcode::*;
                let s1 = matches!(
                    op,
                    M2_mmpyl_s1
                        | M2_mmpyl_rs1
                        | M2_mmpyh_s1
                        | M2_mmpyh_rs1
                        | M2_mmacls_s1
                        | M2_mmacls_rs1
                        | M2_mmachs_s1
                        | M2_mmachs_rs1
                        | M2_mmpyul_s1
                        | M2_mmpyul_rs1
                        | M2_mmpyuh_s1
                        | M2_mmpyuh_rs1
                        | M2_mmaculs_s1
                        | M2_mmaculs_rs1
                        | M2_mmacuhs_s1
                        | M2_mmacuhs_rs1
                );
                let rnd = matches!(
                    op,
                    M2_mmpyl_rs0
                        | M2_mmpyl_rs1
                        | M2_mmpyh_rs0
                        | M2_mmpyh_rs1
                        | M2_mmacls_rs0
                        | M2_mmacls_rs1
                        | M2_mmachs_rs0
                        | M2_mmachs_rs1
                        | M2_mmpyul_rs0
                        | M2_mmpyul_rs1
                        | M2_mmpyuh_rs0
                        | M2_mmpyuh_rs1
                        | M2_mmaculs_rs0
                        | M2_mmaculs_rs1
                        | M2_mmacuhs_rs0
                        | M2_mmacuhs_rs1
                );
                let odd = matches!(
                    op,
                    M2_mmpyh_s0
                        | M2_mmpyh_s1
                        | M2_mmpyh_rs0
                        | M2_mmpyh_rs1
                        | M2_mmachs_s0
                        | M2_mmachs_s1
                        | M2_mmachs_rs0
                        | M2_mmachs_rs1
                        | M2_mmpyuh_s0
                        | M2_mmpyuh_s1
                        | M2_mmpyuh_rs0
                        | M2_mmpyuh_rs1
                        | M2_mmacuhs_s0
                        | M2_mmacuhs_s1
                        | M2_mmacuhs_rs0
                        | M2_mmacuhs_rs1
                );
                let uns = matches!(
                    op,
                    M2_mmpyul_s0
                        | M2_mmpyul_s1
                        | M2_mmpyul_rs0
                        | M2_mmpyul_rs1
                        | M2_mmpyuh_s0
                        | M2_mmpyuh_s1
                        | M2_mmpyuh_rs0
                        | M2_mmpyuh_rs1
                        | M2_mmaculs_s0
                        | M2_mmaculs_s1
                        | M2_mmaculs_rs0
                        | M2_mmaculs_rs1
                        | M2_mmacuhs_s0
                        | M2_mmacuhs_s1
                        | M2_mmacuhs_rs0
                        | M2_mmacuhs_rs1
                );
                let acc = matches!(
                    op,
                    M2_mmacls_s0
                        | M2_mmacls_s1
                        | M2_mmacls_rs0
                        | M2_mmacls_rs1
                        | M2_mmachs_s0
                        | M2_mmachs_s1
                        | M2_mmachs_rs0
                        | M2_mmachs_rs1
                        | M2_mmaculs_s0
                        | M2_mmaculs_s1
                        | M2_mmaculs_rs0
                        | M2_mmaculs_rs1
                        | M2_mmacuhs_s0
                        | M2_mmacuhs_s1
                        | M2_mmacuhs_rs0
                        | M2_mmacuhs_rs1
                );
                let sbase = self.field(b's');
                let tbase = self.field(b't');
                let dbase = if acc { rx_n } else { rd_n } & !1;
                let mut results = Vec::with_capacity(2);
                for w in 0u8..2 {
                    let hi = if odd { 2 * w + 1 } else { 2 * w };
                    // word lane (signed) and the Rtt half (signed or unsigned).
                    let word = self.word_se_w64(self.lifter.hex_reg((sbase & !1) + w));
                    let treg = self.lifter.hex_reg((tbase & !1) + (hi / 2));
                    let half = self.half_ext(treg, hi % 2 == 1, uns);
                    // half is already a non-negative value (uns) or a sign-ext
                    // s16 (signed); widen to W64 so the 32x16 product is exact.
                    let hw = if uns {
                        let z = self.ctx.alloc_vreg();
                        self.emit(OpKind::ZeroExtend {
                            dst: z,
                            src: half,
                            from_width: OpWidth::W32,
                            to_width: OpWidth::W64,
                        });
                        z
                    } else {
                        self.word_se_w64(half)
                    };
                    let prod = self.ctx.alloc_vreg();
                    self.emit(OpKind::MulS {
                        dst_lo: prod,
                        dst_hi: None,
                        src1: word,
                        src2: SrcOperand::Reg(hw),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let scaled = if s1 {
                        let s = self.ctx.alloc_vreg();
                        self.emit(OpKind::Shl {
                            dst: s,
                            src: prod,
                            amount: SrcOperand::Imm(1),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        s
                    } else {
                        prod
                    };
                    let rounded = if rnd {
                        let v = self.ctx.alloc_vreg();
                        self.emit(OpKind::Add {
                            dst: v,
                            src1: scaled,
                            src2: SrcOperand::Imm(0x8000),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        v
                    } else {
                        scaled
                    };
                    let shifted = self.ctx.alloc_vreg();
                    self.emit(OpKind::Sar {
                        dst: shifted,
                        src: rounded,
                        amount: SrcOperand::Imm(16),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let summed = if acc {
                        let a = self.word_se_w64(self.lifter.hex_reg(dbase + w));
                        self.add_w64(a, shifted)
                    } else {
                        shifted
                    };
                    results.push(self.sat32_w64(summed));
                }
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(dbase),
                    src: SrcOperand::Reg(results[0]),
                    width: OpWidth::W32,
                });
                self.emit(OpKind::Mov {
                    dst: self.lifter.hex_reg(dbase + 1),
                    src: SrcOperand::Reg(results[1]),
                    width: OpWidth::W32,
                });
            }

            // Non-sat reduce multiplies (vrmpyh / vrmac / vrcmpy* + acc), 64-bit.
            //   vrmpyh  (M2_vrmpy_s0):  sum of 4 signed 16x16 -> Rdd (no sat/OVF)
            //   vrmac   (M2_vrmac_s0):  += that sum (no sat)
            //   vrcmpyi/r (+_s0c conj): complex-reduce per sem lane pattern
            //   vrcmaci/r (+acc):       += the complex-reduce sum
            // All products are 16x16 (fit i64); the 4-term sum fits i64. No OVF.
            Opcode::M2_vrmpy_s0
            | Opcode::M2_vrmac_s0
            | Opcode::M2_vrcmpyi_s0
            | Opcode::M2_vrcmpyr_s0
            | Opcode::M2_vrcmpyi_s0c
            | Opcode::M2_vrcmpyr_s0c
            | Opcode::M2_vrcmaci_s0
            | Opcode::M2_vrcmacr_s0
            | Opcode::M2_vrcmaci_s0c
            | Opcode::M2_vrcmacr_s0c => {
                let sbase = self.field(b's');
                let tbase = self.field(b't');
                // Each term is mpy16ss(Rss.half[a], Rtt.half[b]) with a sign.
                // (sa, ta, sign) tuples per the sem.
                let terms: &[(u8, u8, bool)] = match op {
                    // vrmpyh: h0*h0 + h1*h1 + h2*h2 + h3*h3
                    Opcode::M2_vrmpy_s0 | Opcode::M2_vrmac_s0 => {
                        &[(0, 0, false), (1, 1, false), (2, 2, false), (3, 3, false)]
                    }
                    // vrcmpyi: h1*h0 + h0*h1 + h3*h2 + h2*h3
                    Opcode::M2_vrcmpyi_s0 | Opcode::M2_vrcmaci_s0 => {
                        &[(1, 0, false), (0, 1, false), (3, 2, false), (2, 3, false)]
                    }
                    // vrcmpyr: h0*h0 - h1*h1 + h2*h2 - h3*h3
                    Opcode::M2_vrcmpyr_s0 | Opcode::M2_vrcmacr_s0 => {
                        &[(0, 0, false), (1, 1, true), (2, 2, false), (3, 3, true)]
                    }
                    // vrcmpyi conj: h1*h0 - h0*h1 + h3*h2 - h2*h3
                    Opcode::M2_vrcmpyi_s0c | Opcode::M2_vrcmaci_s0c => {
                        &[(1, 0, false), (0, 1, true), (3, 2, false), (2, 3, true)]
                    }
                    // vrcmpyr conj: h0*h0 + h1*h1 + h2*h2 + h3*h3
                    _ => &[(0, 0, false), (1, 1, false), (2, 2, false), (3, 3, false)],
                };
                let acc = matches!(
                    op,
                    Opcode::M2_vrmac_s0
                        | Opcode::M2_vrcmaci_s0
                        | Opcode::M2_vrcmacr_s0
                        | Opcode::M2_vrcmaci_s0c
                        | Opcode::M2_vrcmacr_s0c
                );
                let dbase = if acc { rx_n } else { rd_n } & !1;
                let mut sum = if acc {
                    self.read_pair(rx_n)
                } else {
                    let z = self.ctx.alloc_vreg();
                    self.emit(OpKind::Mov {
                        dst: z,
                        src: SrcOperand::Imm(0),
                        width: OpWidth::W64,
                    });
                    z
                };
                for &(sa, tb, neg) in terms {
                    let a = self.pair_half_w64(sbase, sa);
                    let b = self.pair_half_w64(tbase, tb);
                    let p = self.ctx.alloc_vreg();
                    self.emit(OpKind::MulS {
                        dst_lo: p,
                        dst_hi: None,
                        src1: a,
                        src2: SrcOperand::Reg(b),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    sum = if neg {
                        self.sub_w64(sum, p)
                    } else {
                        self.add_w64(sum, p)
                    };
                }
                self.write_pair(dbase, sum);
            }

            // vrmpyweh / vrmpywoh: 2x (32x16) -> 64-bit, no sat (M4_vrmpyeh/oh).
            //   eh: Rss.w1*Rtt.h2 + Rss.w0*Rtt.h0   [each <<1 for _s1]
            //   oh: Rss.w1*Rtt.h3 + Rss.w0*Rtt.h1   [each <<1 for _s1]
            //   _acc forms add the old Rxx pair. Products 32x16 (fit i64); no OVF.
            Opcode::M4_vrmpyeh_s0
            | Opcode::M4_vrmpyeh_s1
            | Opcode::M4_vrmpyoh_s0
            | Opcode::M4_vrmpyoh_s1
            | Opcode::M4_vrmpyeh_acc_s0
            | Opcode::M4_vrmpyeh_acc_s1
            | Opcode::M4_vrmpyoh_acc_s0
            | Opcode::M4_vrmpyoh_acc_s1 => {
                let s1 = matches!(
                    op,
                    Opcode::M4_vrmpyeh_s1
                        | Opcode::M4_vrmpyoh_s1
                        | Opcode::M4_vrmpyeh_acc_s1
                        | Opcode::M4_vrmpyoh_acc_s1
                );
                let odd = matches!(
                    op,
                    Opcode::M4_vrmpyoh_s0
                        | Opcode::M4_vrmpyoh_s1
                        | Opcode::M4_vrmpyoh_acc_s0
                        | Opcode::M4_vrmpyoh_acc_s1
                );
                let acc = matches!(
                    op,
                    Opcode::M4_vrmpyeh_acc_s0
                        | Opcode::M4_vrmpyeh_acc_s1
                        | Opcode::M4_vrmpyoh_acc_s0
                        | Opcode::M4_vrmpyoh_acc_s1
                );
                let sbase = self.field(b's');
                let tbase = self.field(b't');
                // half lanes: even -> (2 for w1, 0 for w0); odd -> (3, 1).
                let (h_hi, h_lo) = if odd { (3u8, 1u8) } else { (2u8, 0u8) };
                let p_hi = {
                    let word = self.word_se_w64(self.lifter.hex_reg((sbase & !1) + 1));
                    let b = self.pair_half_w64(tbase, h_hi);
                    let p = self.ctx.alloc_vreg();
                    self.emit(OpKind::MulS {
                        dst_lo: p,
                        dst_hi: None,
                        src1: word,
                        src2: SrcOperand::Reg(b),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    p
                };
                let p_lo = {
                    let word = self.word_se_w64(self.lifter.hex_reg(sbase & !1));
                    let b = self.pair_half_w64(tbase, h_lo);
                    let p = self.ctx.alloc_vreg();
                    self.emit(OpKind::MulS {
                        dst_lo: p,
                        dst_hi: None,
                        src1: word,
                        src2: SrcOperand::Reg(b),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    p
                };
                let (p_hi, p_lo) = if s1 {
                    let a = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: a,
                        src: p_hi,
                        amount: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    let b = self.ctx.alloc_vreg();
                    self.emit(OpKind::Shl {
                        dst: b,
                        src: p_lo,
                        amount: SrcOperand::Imm(1),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    });
                    (a, b)
                } else {
                    (p_hi, p_lo)
                };
                let mut sum = self.add_w64(p_hi, p_lo);
                if acc {
                    let a = self.read_pair(rx_n);
                    sum = self.add_w64(a, sum);
                }
                let dbase = if acc { rx_n } else { rd_n } & !1;
                self.write_pair(dbase, sum);
            }

            // M7_dcmpy* — 64-bit complex 32x32 multiply, no sat (Rdd / Rxx +=).
            //   prod = (Rss.w[w0] * Rtt.w[w1]) {+,-} (Rss.w[w2] * Rtt.w[w3])
            //   each 32x32 signed product fits i64 (|p| <= 2^62), and the final
            //   result is `(tmp +/- acc) as i64` — a 64-bit-wrapping add/sub. By
            //   modular arithmetic that equals the i64 wrapping op, so the i64
            //   path preserves the low 64 bits. Saturating forms require a wider intermediate.
            //   Per the sem dispatch:  rw  add=F (0,0,1,1); rwc add=T (0,0,1,1);
            //                          iw  add=T (0,1,1,0); iwc add=F (1,0,0,1).
            Opcode::M7_dcmpyrw
            | Opcode::M7_dcmpyrwc
            | Opcode::M7_dcmpyiw
            | Opcode::M7_dcmpyiwc
            | Opcode::M7_dcmpyrw_acc
            | Opcode::M7_dcmpyrwc_acc
            | Opcode::M7_dcmpyiw_acc
            | Opcode::M7_dcmpyiwc_acc => {
                let (add, w0, w1, w2, w3) = match op {
                    Opcode::M7_dcmpyrw | Opcode::M7_dcmpyrw_acc => (false, 0u8, 0u8, 1u8, 1u8),
                    Opcode::M7_dcmpyrwc | Opcode::M7_dcmpyrwc_acc => (true, 0, 0, 1, 1),
                    Opcode::M7_dcmpyiw | Opcode::M7_dcmpyiw_acc => (true, 0, 1, 1, 0),
                    // M7_dcmpyiwc[_acc]
                    _ => (false, 1, 0, 0, 1),
                };
                let acc = matches!(
                    op,
                    Opcode::M7_dcmpyrw_acc
                        | Opcode::M7_dcmpyrwc_acc
                        | Opcode::M7_dcmpyiw_acc
                        | Opcode::M7_dcmpyiwc_acc
                );
                let sbase = self.field(b's');
                let tbase = self.field(b't');
                // 32x32 signed product of word lane `$w` of Rss and `$w2` of Rtt.
                macro_rules! mpy32_w64 {
                    ($sw:expr, $tw:expr) => {{
                        let a = self.word_se_w64(self.lifter.hex_reg((sbase & !1) + $sw));
                        let b = self.word_se_w64(self.lifter.hex_reg((tbase & !1) + $tw));
                        let p = self.ctx.alloc_vreg();
                        self.emit(OpKind::MulS {
                            dst_lo: p,
                            dst_hi: None,
                            src1: a,
                            src2: SrcOperand::Reg(b),
                            width: OpWidth::W64,
                            flags: FlagUpdate::None,
                        });
                        p
                    }};
                }
                let tmp = mpy32_w64!(w0, w1);
                let term2 = mpy32_w64!(w2, w3);
                let mut prod = if add {
                    self.add_w64(tmp, term2)
                } else {
                    self.sub_w64(tmp, term2)
                };
                if acc {
                    let a = self.read_pair(rx_n);
                    prod = self.add_w64(a, prod);
                }
                let dbase = if acc { rx_n } else { rd_n } & !1;
                self.write_pair(dbase, prod);
            }

            // M2_mpyi / M4 mpyi-add / M4 accumulating-logical
            // Rd = Rs * Rt (low 32 bits).
            Opcode::M2_mpyi => {
                self.emit(OpKind::MulU {
                    dst_lo: rd,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Ry = Ru + Rs * Ry  (dest is field y, also a source).
            Opcode::M4_mpyrr_addr => {
                let ry = self.lifter.hex_reg(self.field(b'y'));
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: p,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Reg(ry),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: ry,
                    src1: ru,
                    src2: SrcOperand::Reg(p),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = #u6 + Rs * Rt (extendable imm).
            Opcode::M4_mpyrr_addi => {
                let imm = self.unsigned_imm(b'i');
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: p,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Reg(rt),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rd,
                    src1: p,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = Ru + Rs * #u6 (extendable imm).
            Opcode::M4_mpyri_addr => {
                let imm = self.unsigned_imm(b'i');
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: p,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rd,
                    src1: ru,
                    src2: SrcOperand::Reg(p),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = Ru + Rs * #u6:2 (not extendable; field scaled by 4).
            Opcode::M4_mpyri_addr_u2 => {
                let imm = (self.field(b'i') as u32) << 2;
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: p,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Imm(imm as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rd,
                    src1: ru,
                    src2: SrcOperand::Reg(p),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            // Rd = #u6 + Rs * #U6  (i extendable, I not).
            Opcode::M4_mpyri_addi => {
                let imm_i = self.unsigned_imm(b'i');
                let imm_uu = self.field(b'I') as u32;
                let p = self.ctx.alloc_vreg();
                self.emit(OpKind::MulU {
                    dst_lo: p,
                    dst_hi: None,
                    src1: rs,
                    src2: SrcOperand::Imm(imm_uu as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                self.emit(OpKind::Add {
                    dst: rd,
                    src1: p,
                    src2: SrcOperand::Imm(imm_i as i64),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            _ => return false,
        }
        true
    }
}
