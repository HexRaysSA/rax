use super::*;

impl RiscVCpu {
    /// SEW (element width) in bytes from the current `vtype`.
    #[inline]
    pub(super) fn sew_bytes(&self) -> usize {
        1usize << ((self.vtype >> 3) & 0x7)
    }
    /// VLMAX (maximum element count) for the current `vtype`.
    #[inline]
    fn vlmax_elems(&self) -> usize {
        let sew = 8u64 << ((self.vtype >> 3) & 0x7);
        (match self.vtype & 0x7 {
            0 => VLEN / sew,
            1 => VLEN * 2 / sew,
            2 => VLEN * 4 / sew,
            3 => VLEN * 8 / sew,
            5 => VLEN / 8 / sew,
            6 => VLEN / 4 / sew,
            7 => VLEN / 2 / sew,
            _ => 0,
        }) as usize
    }
    /// Read element `e` (of `eb` bytes) from vector register group `vreg`.
    #[inline]
    pub(super) fn velem(&self, vreg: u8, e: usize, eb: usize) -> u64 {
        let off = vreg as usize * VLENB as usize + e * eb;
        let mut buf = [0u8; 8];
        if off + eb <= self.v.len() {
            buf[..eb].copy_from_slice(&self.v[off..off + eb]);
        }
        u64::from_le_bytes(buf)
    }
    #[inline]
    pub(super) fn set_velem(&mut self, vreg: u8, e: usize, eb: usize, val: u64) {
        let off = vreg as usize * VLENB as usize + e * eb;
        if off + eb <= self.v.len() {
            self.v[off..off + eb].copy_from_slice(&val.to_le_bytes()[..eb]);
        }
    }
    /// Mask bit `e` of `v0`.
    #[inline]
    pub(super) fn vmask_bit(&self, e: usize) -> bool {
        (self.v[e / 8] >> (e % 8)) & 1 != 0
    }
    /// Mask bit `e` of an arbitrary vector register `vreg`.
    #[inline]
    fn vbit(&self, vreg: u8, e: usize) -> bool {
        let byte = vreg as usize * VLENB as usize + e / 8;
        byte < self.v.len() && (self.v[byte] >> (e % 8)) & 1 != 0
    }
    /// Set/clear mask bit `e` of vector register `vreg`.
    #[inline]
    fn set_vmask_bit(&mut self, vreg: u8, e: usize, val: bool) {
        let byte = vreg as usize * VLENB as usize + e / 8;
        if byte < self.v.len() {
            if val {
                self.v[byte] |= 1 << (e % 8);
            } else {
                self.v[byte] &= !(1 << (e % 8));
            }
        }
    }
    #[inline]
    pub(super) fn sew_mask(eb: usize) -> u64 {
        if eb >= 8 {
            u64::MAX
        } else {
            (1u64 << (eb * 8)) - 1
        }
    }

    /// Execute a vector data-path instruction. The tail/mask policy is
    /// undisturbed (only active body elements are written).
    pub(super) fn exec_vector(&mut self, insn: &Insn) -> Result<(), Trap> {
        // Whole-register loads/stores do not depend on vtype and remain legal
        // while vill is set. Every other vector data operation does depend on
        // vtype and must trap without changing vstart.
        if self.vtype >> (self.xbits() - 1) & 1 != 0 && !matches!(insn.op, Op::Vlre | Op::Vsre) {
            return Err(Trap::illegal(insn.raw));
        }
        let vm = (insn.raw >> 25) & 1 != 0; // 1 = unmasked
        vector_validation::validate(self, insn, vm)?;
        let vd = insn.rd;
        let vs2 = insn.rs2;
        let vstart = self.vstart as usize;
        let vl = self.vl as usize;

        match insn.op {
            Op::Vle
            | Op::Vse
            | Op::Vlse
            | Op::Vsse
            | Op::Vlxei
            | Op::Vsxei
            | Op::Vleff
            | Op::Vlseg
            | Op::Vsseg
            | Op::Vlm
            | Op::Vsm
            | Op::Vlre
            | Op::Vsre => self.exec_vector_memory(insn, vm, vd, vstart, vl)?,
            Op::Vmerge => {
                // vmerge.v*m (vm=0): per-element select via v0; vmv.v.* (vm=1):
                // splat the second operand. Both write every body element.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1) & mask,
                    0b011 => sext5(insn.rs1) & mask,
                    _ => 0,
                };
                for e in vstart..vl {
                    let b = if insn.funct3 == 0b000 {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let r = if vm || self.vmask_bit(e) {
                        b
                    } else {
                        self.velem(vs2, e, eb)
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
            }
            Op::Vadd
            | Op::Vsub
            | Op::Vrsub
            | Op::Vand
            | Op::Vor
            | Op::Vxor
            | Op::Vminu
            | Op::Vmin
            | Op::Vmaxu
            | Op::Vmax
            | Op::Vsll
            | Op::Vsrl
            | Op::Vsra => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let bits = (eb * 8) as u32;
                // Operand form: OPIVV(0) uses vs1, OPIVX(4) a scalar, OPIVI(3) imm.
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1) & mask,
                    0b011 => sext5(insn.rs1) & mask,
                    _ => 0,
                };
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let b = if insn.funct3 == 0b000 {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let sa = sext_sew(a, eb);
                    let sb = sext_sew(b, eb);
                    // Shift amount: OPIVI uses the unsigned 5-bit field, else the
                    // low bits of the operand.
                    let sh = if insn.funct3 == 0b011 {
                        insn.rs1 as u32 & (bits - 1)
                    } else {
                        (b as u32) & (bits - 1)
                    };
                    let r = match insn.op {
                        Op::Vadd => a.wrapping_add(b),
                        Op::Vsub => a.wrapping_sub(b),
                        Op::Vrsub => b.wrapping_sub(a),
                        Op::Vand => a & b,
                        Op::Vor => a | b,
                        Op::Vxor => a ^ b,
                        Op::Vminu => a.min(b),
                        Op::Vmaxu => a.max(b),
                        Op::Vmin => {
                            if sa <= sb {
                                a
                            } else {
                                b
                            }
                        }
                        Op::Vmax => {
                            if sa >= sb {
                                a
                            } else {
                                b
                            }
                        }
                        Op::Vsll => a << sh,
                        Op::Vsrl => (a & mask) >> sh,
                        Op::Vsra => (sa >> sh) as u64,
                        _ => unreachable!(),
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
            }
            Op::Vmul
            | Op::Vmulh
            | Op::Vmulhu
            | Op::Vmulhsu
            | Op::Vdivu
            | Op::Vdiv
            | Op::Vremu
            | Op::Vrem => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let bits = (eb * 8) as u32;
                let is_vv = insn.funct3 == 0b010; // OPMVV vs OPMVX
                let scalar = self.x(insn.rs1) & mask;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let b = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let r = match insn.op {
                        Op::Vmul => a.wrapping_mul(b),
                        Op::Vmulhu => vmulh_u(a, b, bits),
                        Op::Vmulh => vmulh_s(a, b, eb, bits),
                        Op::Vmulhsu => vmulh_su(a, b, eb, bits),
                        Op::Vdivu => {
                            if b == 0 {
                                mask
                            } else {
                                a / b
                            }
                        }
                        Op::Vremu => {
                            if b == 0 {
                                a
                            } else {
                                a % b
                            }
                        }
                        Op::Vdiv => vdiv_sew(a, b, eb, bits, false),
                        Op::Vrem => vdiv_sew(a, b, eb, bits, true),
                        _ => unreachable!(),
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
            }
            Op::Vredsum
            | Op::Vredand
            | Op::Vredor
            | Op::Vredxor
            | Op::Vredminu
            | Op::Vredmin
            | Op::Vredmaxu
            | Op::Vredmax => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                // Accumulator seeds from vs1[0]; fold in active vs2 elements.
                let mut acc = self.velem(insn.rs1, 0, eb);
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let x = self.velem(vs2, e, eb);
                    acc = match insn.op {
                        Op::Vredsum => acc.wrapping_add(x),
                        Op::Vredand => acc & x,
                        Op::Vredor => acc | x,
                        Op::Vredxor => acc ^ x,
                        Op::Vredminu => acc.min(x),
                        Op::Vredmaxu => acc.max(x),
                        Op::Vredmin => {
                            if sext_sew(x, eb) < sext_sew(acc, eb) {
                                x
                            } else {
                                acc
                            }
                        }
                        Op::Vredmax => {
                            if sext_sew(x, eb) > sext_sew(acc, eb) {
                                x
                            } else {
                                acc
                            }
                        }
                        _ => unreachable!(),
                    } & mask;
                }
                // vl == 0 leaves vd[0] undisturbed; otherwise write the scalar result.
                if vl > vstart {
                    self.set_velem(vd, 0, eb, acc & mask);
                }
            }
            Op::Vmseq
            | Op::Vmsne
            | Op::Vmsltu
            | Op::Vmslt
            | Op::Vmsleu
            | Op::Vmsle
            | Op::Vmsgtu
            | Op::Vmsgt => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let source = self.vector_snapshot();
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1) & mask,
                    0b011 => sext5(insn.rs1) & mask,
                    _ => 0,
                };
                for e in vstart..vl {
                    if !vm && !Self::snapshot_mask_bit(&source, e) {
                        continue; // masked-off: undisturbed
                    }
                    let a = Self::snapshot_velem(&source, vs2, e, eb);
                    let b = if insn.funct3 == 0b000 {
                        Self::snapshot_velem(&source, insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let (sa, sb) = (sext_sew(a, eb), sext_sew(b, eb));
                    let r = match insn.op {
                        Op::Vmseq => a == b,
                        Op::Vmsne => a != b,
                        Op::Vmsltu => a < b,
                        Op::Vmslt => sa < sb,
                        Op::Vmsleu => a <= b,
                        Op::Vmsle => sa <= sb,
                        Op::Vmsgtu => a > b,
                        Op::Vmsgt => sa > sb,
                        _ => unreachable!(),
                    };
                    self.set_vmask_bit(vd, e, r);
                }
            }
            Op::Vfadd
            | Op::Vfsub
            | Op::Vfrsub
            | Op::Vfmul
            | Op::Vfdiv
            | Op::Vfrdiv
            | Op::Vfmin
            | Op::Vfmax
            | Op::Vfsgnj
            | Op::Vfsgnjn
            | Op::Vfsgnjx
            | Op::Vfsqrt => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let rm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let is_vv = insn.funct3 == 0b001; // OPFVV vs OPFVF
                let scalar = match eb {
                    2 => self.h(insn.rs1),
                    4 => self.s32(insn.rs1),
                    _ => self.f(insn.rs1),
                };
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let r = if insn.op == Op::Vfsqrt {
                        rax_model_riscv::float::sf_sqrt(fmt_eb(eb), a, rm, &mut flags)
                    } else {
                        let b = if is_vv {
                            self.velem(insn.rs1, e, eb)
                        } else {
                            scalar
                        };
                        vfp_bin(insn.op, eb, a, b, rm, &mut flags)
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
                self.accrue(flags);
            }
            Op::Vfmacc
            | Op::Vfnmacc
            | Op::Vfmsac
            | Op::Vfnmsac
            | Op::Vfmadd
            | Op::Vfnmadd
            | Op::Vfmsub
            | Op::Vfnmsub => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let rm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let is_vv = insn.funct3 == 0b001;
                let scalar = match eb {
                    2 => self.h(insn.rs1),
                    4 => self.s32(insn.rs1),
                    _ => self.f(insn.rs1),
                };
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let src = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let vs2e = self.velem(vs2, e, eb);
                    let vde = self.velem(vd, e, eb);
                    let r = vfp_fma(insn.op, eb, src, vs2e, vde, rm, &mut flags);
                    self.set_velem(vd, e, eb, r & mask);
                }
                self.accrue(flags);
            }
            Op::Vfredusum | Op::Vfredosum | Op::Vfredmin | Op::Vfredmax => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let rm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let mut flags = 0u32;
                let mut acc = self.velem(insn.rs1, 0, eb); // vs1[0] seed
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let x = self.velem(vs2, e, eb);
                    let sub = match insn.op {
                        Op::Vfredusum | Op::Vfredosum => Op::Vfadd,
                        Op::Vfredmin => Op::Vfmin,
                        _ => Op::Vfmax,
                    };
                    acc = vfp_bin(sub, eb, acc, x, rm, &mut flags) & mask;
                }
                if vl > vstart {
                    self.set_velem(vd, 0, eb, acc & mask);
                }
                self.accrue(flags);
            }
            Op::VfcvtXuF
            | Op::VfcvtXF
            | Op::VfcvtFXu
            | Op::VfcvtFX
            | Op::VfcvtRtzXuF
            | Op::VfcvtRtzXF => {
                // Single-width FP <-> integer conversions at SEW.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let frm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let to_int = matches!(
                    insn.op,
                    Op::VfcvtXuF | Op::VfcvtXF | Op::VfcvtRtzXuF | Op::VfcvtRtzXF
                );
                let signed = matches!(insn.op, Op::VfcvtXF | Op::VfcvtRtzXF | Op::VfcvtFX);
                let rm = if matches!(insn.op, Op::VfcvtRtzXuF | Op::VfcvtRtzXF) {
                    RoundingMode::Rtz
                } else {
                    frm
                };
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let r = if to_int {
                        match eb {
                            2 => rax_model_riscv::float::ftoi(
                                rax_model_riscv::float::h_widen(a as u16),
                                signed,
                                16,
                                rm,
                                &mut flags,
                            ),
                            4 => rax_model_riscv::float::ftoi(
                                f32::from_bits(a as u32),
                                signed,
                                32,
                                rm,
                                &mut flags,
                            ),
                            _ => rax_model_riscv::float::ftoi(
                                f64::from_bits(a),
                                signed,
                                64,
                                rm,
                                &mut flags,
                            ),
                        }
                    } else {
                        let v: i128 = if signed {
                            sext_sew(a, eb) as i128
                        } else {
                            a as i128
                        };
                        rax_model_riscv::float::itof_fmt(fmt_eb(eb), v, frm, &mut flags)
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
                self.accrue(flags);
            }
            Op::Vwredsumu | Op::Vwredsum => {
                // Widening integer sum reduction: 2*SEW accumulator seeded by vs1[0].
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let web = eb * 2;
                let wmask = Self::sew_mask(web);
                let signed = insn.op == Op::Vwredsum;
                let mut acc = self.velem(insn.rs1, 0, web);
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let x = self.velem(vs2, e, eb);
                    let xe = if signed { sext_sew(x, eb) as u64 } else { x };
                    acc = acc.wrapping_add(xe) & wmask;
                }
                if vl > vstart {
                    self.set_velem(vd, 0, web, acc & wmask);
                }
            }
            Op::Vfwredusum | Op::Vfwredosum => {
                // Widening FP sum reduction: 2*SEW accumulator seeded by vs1[0].
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let web = eb * 2;
                let wmask = Self::sew_mask(web);
                let frm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let mut flags = 0u32;
                let mut acc = self.velem(insn.rs1, 0, web);
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let x = rax_model_riscv::float::fcvt_round(
                        fmt_eb(eb),
                        fmt_eb(web),
                        self.velem(vs2, e, eb),
                        frm,
                        &mut flags,
                    );
                    acc = vfp_bin(Op::Vfadd, web, acc, x, frm, &mut flags) & wmask;
                }
                if vl > vstart {
                    self.set_velem(vd, 0, web, acc & wmask);
                }
                self.accrue(flags);
            }
            Op::Vfwmacc | Op::Vfwnmacc | Op::Vfwmsac | Op::Vfwnmsac => {
                // Widening FP FMA: vs1/vs2 widened to 2*SEW, fused into 2*SEW vd.
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let web = eb * 2;
                let wmask = Self::sew_mask(web);
                let frm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let is_vv = insn.funct3 == 0b001;
                let base = match insn.op {
                    Op::Vfwmacc => Op::Vfmacc,
                    Op::Vfwnmacc => Op::Vfnmacc,
                    Op::Vfwmsac => Op::Vfmsac,
                    _ => Op::Vfnmsac,
                };
                let scalar = match eb {
                    2 => self.h(insn.rs1),
                    _ => self.s32(insn.rs1),
                };
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let s_narrow = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let src = rax_model_riscv::float::fcvt_round(
                        fmt_eb(eb),
                        fmt_eb(web),
                        s_narrow,
                        frm,
                        &mut flags,
                    );
                    let v2 = rax_model_riscv::float::fcvt_round(
                        fmt_eb(eb),
                        fmt_eb(web),
                        self.velem(vs2, e, eb),
                        frm,
                        &mut flags,
                    );
                    let vde = self.velem(vd, e, web);
                    let r = vfp_fma(base, web, src, v2, vde, frm, &mut flags);
                    self.set_velem(vd, e, web, r & wmask);
                }
                self.accrue(flags);
            }
            Op::Vfwadd | Op::Vfwsub | Op::Vfwmul | Op::VfwaddW | Op::VfwsubW => {
                // Widening FP arithmetic: operands widened to 2*SEW, op at 2*SEW.
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let web = eb * 2;
                let wmask = Self::sew_mask(web);
                let frm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let is_vv = insn.funct3 == 0b001;
                let wide_vs2 = matches!(insn.op, Op::VfwaddW | Op::VfwsubW);
                let scalar = match eb {
                    2 => self.h(insn.rs1),
                    _ => self.s32(insn.rs1),
                };
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let aw = if wide_vs2 {
                        self.velem(vs2, e, web)
                    } else {
                        rax_model_riscv::float::fcvt_round(
                            fmt_eb(eb),
                            fmt_eb(web),
                            self.velem(vs2, e, eb),
                            frm,
                            &mut flags,
                        )
                    };
                    let braw = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let bw = rax_model_riscv::float::fcvt_round(
                        fmt_eb(eb),
                        fmt_eb(web),
                        braw,
                        frm,
                        &mut flags,
                    );
                    let r = match insn.op {
                        Op::Vfwadd | Op::VfwaddW => {
                            vfp_bin(Op::Vfadd, web, aw, bw, frm, &mut flags)
                        }
                        Op::Vfwsub | Op::VfwsubW => {
                            vfp_bin(Op::Vfsub, web, aw, bw, frm, &mut flags)
                        }
                        _ => vfp_bin(Op::Vfmul, web, aw, bw, frm, &mut flags),
                    };
                    self.set_velem(vd, e, web, r & wmask);
                }
                self.accrue(flags);
            }
            Op::VfwcvtXuF
            | Op::VfwcvtXF
            | Op::VfwcvtFXu
            | Op::VfwcvtFX
            | Op::VfwcvtFF
            | Op::VfwcvtRtzXuF
            | Op::VfwcvtRtzXF => {
                // Widening conversions: SEW source -> 2*SEW result.
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let web = eb * 2;
                let wmask = Self::sew_mask(web);
                let frm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let r = match insn.op {
                        Op::VfwcvtXuF | Op::VfwcvtXF | Op::VfwcvtRtzXuF | Op::VfwcvtRtzXF => {
                            let signed = matches!(insn.op, Op::VfwcvtXF | Op::VfwcvtRtzXF);
                            let rm = if matches!(insn.op, Op::VfwcvtRtzXuF | Op::VfwcvtRtzXF) {
                                RoundingMode::Rtz
                            } else {
                                frm
                            };
                            match eb {
                                2 => rax_model_riscv::float::ftoi(
                                    rax_model_riscv::float::h_widen(a as u16),
                                    signed,
                                    32,
                                    rm,
                                    &mut flags,
                                ),
                                _ => rax_model_riscv::float::ftoi(
                                    f32::from_bits(a as u32),
                                    signed,
                                    64,
                                    rm,
                                    &mut flags,
                                ),
                            }
                        }
                        Op::VfwcvtFXu | Op::VfwcvtFX => {
                            let v: i128 = if insn.op == Op::VfwcvtFX {
                                sext_sew(a, eb) as i128
                            } else {
                                a as i128
                            };
                            rax_model_riscv::float::itof_fmt(fmt_eb(web), v, frm, &mut flags)
                        }
                        _ => rax_model_riscv::float::fcvt_round(
                            fmt_eb(eb),
                            fmt_eb(web),
                            a,
                            frm,
                            &mut flags,
                        ),
                    };
                    self.set_velem(vd, e, web, r & wmask);
                }
                self.accrue(flags);
            }
            Op::VfncvtXuF
            | Op::VfncvtXF
            | Op::VfncvtFXu
            | Op::VfncvtFX
            | Op::VfncvtFF
            | Op::VfncvtRodFF
            | Op::VfncvtRtzXuF
            | Op::VfncvtRtzXF => self.exec_vector_narrow_conversion(insn, vm)?,
            Op::Vmfeq | Op::Vmfne | Op::Vmflt | Op::Vmfle | Op::Vmfgt | Op::Vmfge => {
                let eb = self.sew_bytes();
                let is_vv = insn.funct3 == 0b001;
                let source = self.vector_snapshot();
                let scalar = match eb {
                    2 => self.h(insn.rs1),
                    4 => self.s32(insn.rs1),
                    _ => self.f(insn.rs1),
                };
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !Self::snapshot_mask_bit(&source, e) {
                        continue;
                    }
                    let a = Self::snapshot_velem(&source, vs2, e, eb);
                    let b = if is_vv {
                        Self::snapshot_velem(&source, insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let r = vfp_cmp(insn.op, eb, a, b, &mut flags);
                    self.set_vmask_bit(vd, e, r);
                }
                self.accrue(flags);
            }
            Op::VzextVf2
            | Op::VsextVf2
            | Op::VzextVf4
            | Op::VsextVf4
            | Op::VzextVf8
            | Op::VsextVf8 => {
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let (factor, signed) = match insn.op {
                    Op::VzextVf2 => (2usize, false),
                    Op::VsextVf2 => (2, true),
                    Op::VzextVf4 => (4, false),
                    Op::VsextVf4 => (4, true),
                    Op::VzextVf8 => (8, false),
                    _ => (8, true),
                };
                if eb < factor {
                    return Err(Trap::illegal(insn.raw)); // SEW too narrow for the source
                }
                let neb = eb / factor; // narrow source element width
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let src = self.velem(vs2, e, neb);
                    let v = if signed {
                        sext_sew(src, neb) as u64
                    } else {
                        src
                    };
                    self.set_velem(vd, e, eb, v & mask);
                }
            }
            Op::Vmand
            | Op::Vmnand
            | Op::Vmandn
            | Op::Vmxor
            | Op::Vmor
            | Op::Vmnor
            | Op::Vmorn
            | Op::Vmxnor => {
                // Mask-register logicals: vd.bit[i] = vs2.bit[i] OP vs1.bit[i],
                // always unmasked, over the body [vstart, vl). The vm=0 form is
                // reserved and must raise an illegal-instruction trap.
                if !vm {
                    return Err(Trap::illegal(insn.raw));
                }
                for e in vstart..vl {
                    let a = self.vbit(vs2, e);
                    let b = self.vbit(insn.rs1, e);
                    let r = match insn.op {
                        Op::Vmand => a & b,
                        Op::Vmnand => !(a & b),
                        Op::Vmandn => a & !b,
                        Op::Vmxor => a ^ b,
                        Op::Vmor => a | b,
                        Op::Vmnor => !(a | b),
                        Op::Vmorn => a | !b,
                        Op::Vmxnor => !(a ^ b),
                        _ => unreachable!(),
                    };
                    self.set_vmask_bit(vd, e, r);
                }
            }
            Op::Vslideup => {
                // vd[i] = vs2[i - offset] for i >= offset; lower elements untouched.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let offset = if insn.funct3 == 0b011 {
                    insn.rs1 as u64
                } else {
                    self.x(insn.rs1)
                };
                let start = vstart.max(offset as usize);
                for e in start..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let v = self.velem(vs2, e - offset as usize, eb);
                    self.set_velem(vd, e, eb, v & mask);
                }
            }
            Op::Vslidedown => {
                // vd[i] = vs2[i + offset], or 0 when i + offset >= VLMAX.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let vlmax = self.vlmax_elems() as u64;
                let offset = if insn.funct3 == 0b011 {
                    insn.rs1 as u64
                } else {
                    self.x(insn.rs1)
                };
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    // A guest-controlled scalar offset can be huge; saturate so
                    // an overflowing i+offset stays >= VLMAX and zeroes the lane
                    // rather than wrapping back into an in-range source index.
                    let src = (e as u64).saturating_add(offset);
                    let v = if src < vlmax {
                        self.velem(vs2, src as usize, eb)
                    } else {
                        0
                    };
                    self.set_velem(vd, e, eb, v & mask);
                }
            }
            Op::Vslide1up | Op::Vfslide1up => {
                // vd[0] = scalar; vd[i] = vs2[i-1] for i >= 1.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let scalar = if insn.op == Op::Vfslide1up {
                    match eb {
                        2 => self.h(insn.rs1),
                        4 => self.s32(insn.rs1),
                        _ => self.f(insn.rs1),
                    }
                } else {
                    self.x(insn.rs1)
                } & mask;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let v = if e == 0 {
                        scalar
                    } else {
                        self.velem(vs2, e - 1, eb)
                    };
                    self.set_velem(vd, e, eb, v & mask);
                }
            }
            Op::Vslide1down | Op::Vfslide1down => {
                // vd[i] = vs2[i+1] for i < vl-1; vd[vl-1] = scalar.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let scalar = if insn.op == Op::Vfslide1down {
                    match eb {
                        2 => self.h(insn.rs1),
                        4 => self.s32(insn.rs1),
                        _ => self.f(insn.rs1),
                    }
                } else {
                    self.x(insn.rs1)
                } & mask;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let v = if e + 1 < vl {
                        self.velem(vs2, e + 1, eb)
                    } else {
                        scalar
                    };
                    self.set_velem(vd, e, eb, v & mask);
                }
            }
            Op::Vwaddu
            | Op::Vwadd
            | Op::Vwsubu
            | Op::Vwsub
            | Op::VwadduW
            | Op::VwaddW
            | Op::VwsubuW
            | Op::VwsubW => {
                // Widening add/subtract: 2*SEW result. `.w` forms read a wide vs2.
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw)); // 2*SEW must fit ELEN=64
                }
                let web = eb * 2;
                let wmask = Self::sew_mask(web);
                let signed = matches!(insn.op, Op::Vwadd | Op::Vwsub | Op::VwaddW | Op::VwsubW);
                let sub = matches!(insn.op, Op::Vwsubu | Op::Vwsub | Op::VwsubuW | Op::VwsubW);
                let wide_vs2 =
                    matches!(insn.op, Op::VwadduW | Op::VwaddW | Op::VwsubuW | Op::VwsubW);
                let is_vv = insn.funct3 == 0b010;
                let scalar = self.x(insn.rs1) & Self::sew_mask(eb);
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a: i128 = if wide_vs2 {
                        let raw = self.velem(vs2, e, web);
                        if signed {
                            sext_sew(raw, web) as i128
                        } else {
                            raw as i128
                        }
                    } else {
                        let raw = self.velem(vs2, e, eb);
                        if signed {
                            sext_sew(raw, eb) as i128
                        } else {
                            raw as i128
                        }
                    };
                    let braw = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let b: i128 = if signed {
                        sext_sew(braw, eb) as i128
                    } else {
                        braw as i128
                    };
                    let r = if sub { a - b } else { a + b };
                    self.set_velem(vd, e, web, (r as u64) & wmask);
                }
            }
            Op::Vwmulu
            | Op::Vwmulsu
            | Op::Vwmul
            | Op::Vwmaccu
            | Op::Vwmacc
            | Op::Vwmaccsu
            | Op::Vwmaccus => {
                // Widening multiply / multiply-accumulate: 2*SEW product into vd group.
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let web = eb * 2;
                let wmask = Self::sew_mask(web);
                // Signedness of (a = vs2, b = vs1/rs1 multiplier).
                let (a_signed, b_signed) = match insn.op {
                    Op::Vwmulu | Op::Vwmaccu => (false, false),
                    Op::Vwmul | Op::Vwmacc => (true, true),
                    Op::Vwmulsu | Op::Vwmaccus => (true, false),
                    _ => (false, true), // Vwmaccsu
                };
                let is_vv = insn.funct3 == 0b010;
                let is_mac = matches!(
                    insn.op,
                    Op::Vwmaccu | Op::Vwmacc | Op::Vwmaccsu | Op::Vwmaccus
                );
                let scalar = self.x(insn.rs1) & Self::sew_mask(eb);
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let araw = self.velem(vs2, e, eb);
                    let braw = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let av: i128 = if a_signed {
                        sext_sew(araw, eb) as i128
                    } else {
                        araw as i128
                    };
                    let bv: i128 = if b_signed {
                        sext_sew(braw, eb) as i128
                    } else {
                        braw as i128
                    };
                    let mut prod = av * bv;
                    if is_mac {
                        prod = prod.wrapping_add(self.velem(vd, e, web) as i128);
                    }
                    self.set_velem(vd, e, web, (prod as u64) & wmask);
                }
            }
            Op::ThVmaqa | Op::ThVmaqau | Op::ThVmaqasu | Op::ThVmaqaus => {
                // XTheadVdot accumulates four 8-bit products into each 32-bit
                // destination lane. `vl` counts destination lanes, while v0 mask
                // bits gate the individual 8-bit source products.
                let eb = self.sew_bytes();
                if eb != 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let scalar = ((insn.raw >> 26) & 1) != 0;
                let (src1_signed, src2_signed) = match insn.op {
                    Op::ThVmaqa => (true, true),
                    Op::ThVmaqau => (false, false),
                    Op::ThVmaqasu => (true, false),
                    Op::ThVmaqaus => (false, true),
                    _ => unreachable!(),
                };
                for e in vstart..vl {
                    let a = if scalar {
                        self.x(insn.rs1) as u32
                    } else {
                        self.velem(insn.rs1, e, eb) as u32
                    };
                    let b = self.velem(vs2, e, eb) as u32;
                    let mut sum = 0i64;
                    for byte in 0..4 {
                        if vm || self.vmask_bit(e * 4 + byte) {
                            let av = th_vdot_byte((a >> (byte * 8)) as u8, src1_signed);
                            let bv = th_vdot_byte((b >> (byte * 8)) as u8, src2_signed);
                            sum += av * bv;
                        }
                    }
                    let acc = self.velem(vd, e, eb) as u32;
                    self.set_velem(vd, e, eb, acc.wrapping_add(sum as u32) as u64);
                }
            }
            Op::Vnsrl | Op::Vnsra | Op::Vnclipu | Op::Vnclip => {
                // Narrowing shift/clip: 2*SEW source vs2 -> SEW result.
                let eb = self.sew_bytes();
                if eb > 4 {
                    return Err(Trap::illegal(insn.raw));
                }
                let web = eb * 2;
                let mask = Self::sew_mask(eb);
                let bits = (eb * 8) as u32;
                let sh_mask = (web * 8 - 1) as u32;
                let vxrm = self.vxrm;
                let smax = (1i128 << (bits - 1)) - 1;
                let smin = -(1i128 << (bits - 1));
                let is_clip = matches!(insn.op, Op::Vnclipu | Op::Vnclip);
                let signed = matches!(insn.op, Op::Vnsra | Op::Vnclip);
                let is_vv = insn.funct3 == 0b000;
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1),
                    0b011 => insn.rs1 as u64,
                    _ => 0,
                };
                let mut sat = false;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let aw = self.velem(vs2, e, web);
                    let sh = (if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    }) as u32
                        & sh_mask;
                    let r = if !is_clip {
                        if signed {
                            (sext_sew(aw, web) >> sh) as u64
                        } else {
                            aw >> sh
                        }
                    } else if !signed {
                        let v = (aw >> sh) as u128 + round_incr(aw as u128, sh, vxrm);
                        if v > mask as u128 {
                            sat = true;
                            mask
                        } else {
                            v as u64
                        }
                    } else {
                        let sa = sext_sew(aw, web) as i128;
                        let v = (sa >> sh) + round_incr(sa as u128, sh, vxrm) as i128;
                        if v > smax {
                            sat = true;
                            smax as u64
                        } else if v < smin {
                            sat = true;
                            smin as u64
                        } else {
                            v as u64
                        }
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
                if sat {
                    self.vxsat = 1;
                }
            }
            Op::Vssrl | Op::Vssra => {
                // Scaling shift right by (amount & (SEW-1)), rounded per vxrm.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let bits = (eb * 8) as u32;
                let shmask = bits - 1;
                let vxrm = self.vxrm;
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1),
                    0b011 => insn.rs1 as u64, // unsigned 5-bit shift immediate
                    _ => 0,
                };
                let is_vv = insn.funct3 == 0b000;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let sh = (if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    }) as u32
                        & shmask;
                    let incr = round_incr(a as u128, sh, vxrm);
                    let res = if insn.op == Op::Vssrl {
                        ((a >> sh) as u128 + incr) as u64
                    } else {
                        (sext_sew(a, eb) >> sh).wrapping_add(incr as i64) as u64
                    };
                    self.set_velem(vd, e, eb, res & mask);
                }
            }
            Op::Vsmul => {
                // Signed fractional multiply: (a*b) >> (SEW-1), rounded + saturated.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let bits = (eb * 8) as u32;
                let smax = (1i128 << (bits - 1)) - 1;
                let smin = -(1i128 << (bits - 1));
                let vxrm = self.vxrm;
                let is_vv = insn.funct3 == 0b000;
                let scalar = self.x(insn.rs1) & mask;
                let mut sat = false;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let b = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let prod = sext_sew(a, eb) as i128 * sext_sew(b, eb) as i128;
                    let incr = round_incr(prod as u128, bits - 1, vxrm) as i128;
                    let mut r = (prod >> (bits - 1)) + incr;
                    if r > smax {
                        r = smax;
                        sat = true;
                    } else if r < smin {
                        r = smin;
                        sat = true;
                    }
                    self.set_velem(vd, e, eb, r as u64 & mask);
                }
                if sat {
                    self.vxsat = 1;
                }
            }
            Op::Vaaddu | Op::Vaadd | Op::Vasubu | Op::Vasub => {
                // Averaging add/subtract: (a +/- b) >> 1, rounded per vxrm.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let bits = (eb * 8) as u32;
                let m2: u128 = if bits >= 64 {
                    u128::MAX
                } else {
                    (1u128 << (2 * bits)) - 1
                };
                let vxrm = self.vxrm;
                let is_vv = insn.funct3 == 0b010;
                let scalar = self.x(insn.rs1) & mask;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let b = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let res = match insn.op {
                        Op::Vaaddu => {
                            let v = a as u128 + b as u128;
                            ((v >> 1) + round_incr(v, 1, vxrm)) as u64
                        }
                        Op::Vasubu => {
                            let v = (a as u128).wrapping_sub(b as u128) & m2;
                            ((v >> 1) + round_incr(v, 1, vxrm)) as u64
                        }
                        Op::Vaadd => {
                            let v = sext_sew(a, eb) as i128 + sext_sew(b, eb) as i128;
                            ((v >> 1) + round_incr(v as u128, 1, vxrm) as i128) as u64
                        }
                        _ => {
                            let v = sext_sew(a, eb) as i128 - sext_sew(b, eb) as i128;
                            ((v >> 1) + round_incr(v as u128, 1, vxrm) as i128) as u64
                        }
                    };
                    self.set_velem(vd, e, eb, res & mask);
                }
            }
            Op::Vsaddu | Op::Vsadd | Op::Vssubu | Op::Vssub => {
                // Saturating fixed-point add/subtract; sets vxsat on clamp.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let bits = (eb * 8) as u32;
                let smax = (1i128 << (bits - 1)) - 1;
                let smin = -(1i128 << (bits - 1));
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1) & mask,
                    0b011 => sext5(insn.rs1) & mask,
                    _ => 0,
                };
                let is_vv = insn.funct3 == 0b000;
                let mut sat = false;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let b = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let (r, s) = match insn.op {
                        Op::Vsaddu => {
                            let full = a as u128 + b as u128;
                            if full > mask as u128 {
                                (mask, true)
                            } else {
                                (full as u64, false)
                            }
                        }
                        Op::Vssubu => {
                            if a < b {
                                (0, true)
                            } else {
                                (a - b, false)
                            }
                        }
                        Op::Vsadd => {
                            let sum = sext_sew(a, eb) as i128 + sext_sew(b, eb) as i128;
                            if sum > smax {
                                (smax as u64 & mask, true)
                            } else if sum < smin {
                                (smin as u64 & mask, true)
                            } else {
                                (sum as u64 & mask, false)
                            }
                        }
                        _ => {
                            let diff = sext_sew(a, eb) as i128 - sext_sew(b, eb) as i128;
                            if diff > smax {
                                (smax as u64 & mask, true)
                            } else if diff < smin {
                                (smin as u64 & mask, true)
                            } else {
                                (diff as u64 & mask, false)
                            }
                        }
                    };
                    self.set_velem(vd, e, eb, r & mask);
                    sat |= s;
                }
                if sat {
                    self.vxsat = 1;
                }
            }
            Op::Vadc | Op::Vsbc => {
                // vd[i] = vs2[i] +/- op[i] +/- v0.mask[i]; every body lane written.
                // These consume the v0 carry/borrow-in and are only defined in
                // the masked (vm=0) form with a non-v0 destination.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1) & mask,
                    0b011 => sext5(insn.rs1) & mask,
                    _ => 0,
                };
                let is_vv = insn.funct3 == 0b000;
                for e in vstart..vl {
                    let a = self.velem(vs2, e, eb);
                    let b = if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar
                    };
                    let cin = self.vmask_bit(e) as u64; // v0 carry/borrow-in
                    let r = if insn.op == Op::Vadc {
                        a.wrapping_add(b).wrapping_add(cin)
                    } else {
                        a.wrapping_sub(b).wrapping_sub(cin)
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
            }
            Op::Vmadc | Op::Vmsbc => {
                // vd.mask[i] = carry/borrow-out; carry-in from v0 only when vm == 0.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb) as u128;
                let source = self.vector_snapshot();
                let scalar = match insn.funct3 {
                    0b100 => self.x(insn.rs1) & Self::sew_mask(eb),
                    0b011 => sext5(insn.rs1) & Self::sew_mask(eb),
                    _ => 0,
                };
                let is_vv = insn.funct3 == 0b000;
                let use_cin = !vm;
                for e in vstart..vl {
                    let a = Self::snapshot_velem(&source, vs2, e, eb) as u128;
                    let b = if is_vv {
                        Self::snapshot_velem(&source, insn.rs1, e, eb)
                    } else {
                        scalar
                    } as u128;
                    let cin = if use_cin {
                        Self::snapshot_mask_bit(&source, e) as u128
                    } else {
                        0
                    };
                    let out = if insn.op == Op::Vmadc {
                        a + b + cin > mask
                    } else {
                        a < b + cin
                    };
                    self.set_vmask_bit(vd, e, out);
                }
            }
            Op::Vfrsqrt7 | Op::Vfrec7 => {
                // 7-bit reciprocal / reciprocal-sqrt estimates.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let rm = RoundingMode::from_bits(self.frm()).unwrap_or(RoundingMode::Rne);
                let mut flags = 0u32;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let a = self.velem(vs2, e, eb);
                    let r = if insn.op == Op::Vfrsqrt7 {
                        rax_model_riscv::float::vfrsqrt7(fmt_eb(eb), a, &mut flags)
                    } else {
                        rax_model_riscv::float::vfrec7(fmt_eb(eb), a, rm, &mut flags)
                    };
                    self.set_velem(vd, e, eb, r & mask);
                }
                self.accrue(flags);
            }
            Op::Vfclass => {
                // vd[i] = 10-bit IEEE class of vs2[i].
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let r = rax_model_riscv::float::fclass_bits(fmt_eb(eb), self.velem(vs2, e, eb));
                    self.set_velem(vd, e, eb, r & mask);
                }
            }
            Op::Vmvr => {
                self.exec_whole_register_move(insn, vm)?;
            }
            Op::Vcompress => {
                // vcompress.vm is unmasked (vm=1), is not restartable (vstart
                // must be 0), and its destination group must not overlap the
                // source vs2 group or the single-register mask source vs1.
                let emul: u8 = match self.vtype & 0x7 {
                    1 => 2,
                    2 => 4,
                    3 => 8,
                    _ => 1, // LMUL=1 and all fractional LMULs occupy one register
                };
                let overlaps = |a: u8, an: u8, b: u8, bn: u8| a < b + bn && b < a + an;
                if !vm
                    || vstart != 0
                    || overlaps(vd, emul, vs2, emul)
                    || overlaps(vd, emul, insn.rs1, 1)
                {
                    return Err(Trap::illegal(insn.raw));
                }
                // Pack vs2 elements whose vs1 mask bit is set into the low lanes of vd.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let mut out = vstart;
                for e in vstart..vl {
                    if self.vbit(insn.rs1, e) {
                        let v = self.velem(vs2, e, eb);
                        self.set_velem(vd, out, eb, v & mask);
                        out += 1;
                    }
                }
            }
            Op::Vrgather | Op::Vrgatherei16 => {
                // vd[i] = vs2[index(i)], or 0 when the index is >= VLMAX.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let vlmax = self.vlmax_elems() as u64;
                let scalar_idx = match insn.funct3 {
                    0b100 => self.x(insn.rs1), // vx
                    0b011 => insn.rs1 as u64,  // vi (zero-extended imm)
                    _ => 0,
                };
                let ei16 = insn.op == Op::Vrgatherei16;
                let is_vv = insn.funct3 == 0b000;
                // The destination group must not overlap the source vs2 group,
                // nor (for vv/ei16) the index vector group; such encodings are
                // reserved and must trap rather than gather in place.
                let data_emul: u8 = match self.vtype & 0x7 {
                    1 => 2,
                    2 => 4,
                    3 => 8,
                    _ => 1,
                };
                let overlaps = |a: u8, an: u8, b: u8, bn: u8| a < b + bn && b < a + an;
                if overlaps(vd, data_emul, vs2, data_emul) {
                    return Err(Trap::illegal(insn.raw));
                }
                if is_vv || ei16 {
                    let idx_regs = if ei16 {
                        // Index EEW=16, so its EMUL (in registers) is
                        // ceil(data_emul * 16 / SEW), at least one register.
                        let sew_bits = 8u32 << ((self.vtype >> 3) & 0x7);
                        ((data_emul as u32 * 16 + sew_bits - 1) / sew_bits).max(1) as u8
                    } else {
                        data_emul
                    };
                    if overlaps(vd, data_emul, insn.rs1, idx_regs) {
                        return Err(Trap::illegal(insn.raw));
                    }
                }
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let idx = if ei16 {
                        self.velem(insn.rs1, e, 2) // 16-bit index element
                    } else if is_vv {
                        self.velem(insn.rs1, e, eb)
                    } else {
                        scalar_idx
                    };
                    let v = if idx < vlmax {
                        self.velem(vs2, idx as usize, eb)
                    } else {
                        0
                    };
                    self.set_velem(vd, e, eb, v & mask);
                }
            }
            Op::Vcpop => {
                // x[rd] = number of active mask bits set in vs2. This reduction
                // is not restartable: a non-zero vstart is reserved and traps.
                if vstart != 0 {
                    return Err(Trap::illegal(insn.raw));
                }
                let mut count = 0u64;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    if self.vbit(vs2, e) {
                        count += 1;
                    }
                }
                self.set_x(insn.rd, count);
            }
            Op::Vfirst => {
                // x[rd] = index of first active set mask bit, or -1. Not
                // restartable: a non-zero vstart is reserved and traps.
                if vstart != 0 {
                    return Err(Trap::illegal(insn.raw));
                }
                let mut idx: i64 = -1;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    if self.vbit(vs2, e) {
                        idx = e as i64;
                        break;
                    }
                }
                self.set_x(insn.rd, idx as u64);
            }
            Op::Vmsbf | Op::Vmsif | Op::Vmsof => {
                // Set-before / set-including / set-only the first active set bit.
                // Their non-restartable and register-overlap constraints are
                // checked before any vector state can be modified.
                let mut found = false;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue; // masked-off destination undisturbed
                    }
                    let s = self.vbit(vs2, e);
                    let out = if !found {
                        if s {
                            found = true;
                            insn.op != Op::Vmsbf // bf->0, if/of->1 at the first set
                        } else {
                            insn.op != Op::Vmsof // bf/if->1, of->0 before the first set
                        }
                    } else {
                        false
                    };
                    self.set_vmask_bit(vd, e, out);
                }
            }
            Op::Viota => {
                // vd[i] = count of active set bits in vs2 strictly before i.
                // This prefix scan is not restartable: non-zero vstart traps.
                if vstart != 0 {
                    return Err(Trap::illegal(insn.raw));
                }
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                let mut sum = 0u64;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    self.set_velem(vd, e, eb, sum & mask);
                    if self.vbit(vs2, e) {
                        sum += 1;
                    }
                }
            }
            Op::Vid => {
                // vd[i] = i (element index); source vs2 ignored.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    self.set_velem(vd, e, eb, (e as u64) & mask);
                }
            }
            Op::VmvXS => {
                // x[rd] = sign-extended lane 0 of vs2 (ignores vl/vstart).
                let eb = self.sew_bytes();
                let v = sext_sew(self.velem(vs2, 0, eb), eb) as u64;
                self.set_x(insn.rd, v);
            }
            Op::VfmvFS => {
                // f[rd] = NaN-boxed lane 0 of vs2 (ignores vl/vstart).
                let eb = self.sew_bytes();
                let v = self.velem(vs2, 0, eb);
                match eb {
                    2 => self.wf16(insn.rd, v as u16),
                    4 => self.wf32(insn.rd, v as u32),
                    _ => self.wf64(insn.rd, v),
                }
            }
            Op::VmvSX => {
                // vd[0] = x[rs1] (low SEW); no-op when vstart >= vl.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                if vstart < vl {
                    self.set_velem(vd, 0, eb, self.x(insn.rs1) & mask);
                }
            }
            Op::VfmvSF => {
                // vd[0] = f[rs1] (low SEW); no-op when vstart >= vl.
                let eb = self.sew_bytes();
                let mask = Self::sew_mask(eb);
                if vstart < vl {
                    let s = match eb {
                        2 => self.h(insn.rs1),
                        4 => self.s32(insn.rs1),
                        _ => self.f(insn.rs1),
                    };
                    self.set_velem(vd, 0, eb, s & mask);
                }
            }
            _ => return Err(Trap::illegal(insn.raw)),
        }
        self.vstart = 0;
        Ok(())
    }
}

/// Sign-extend an `eb`-byte element value to a signed 64-bit integer.
#[inline]
pub(super) fn sext_sew(val: u64, eb: usize) -> i64 {
    let shift = 64 - eb * 8;
    if shift == 0 {
        val as i64
    } else {
        ((val << shift) as i64) >> shift
    }
}

#[inline]
fn th_vdot_byte(v: u8, signed: bool) -> i64 {
    if signed { (v as i8) as i64 } else { v as i64 }
}

/// Fixed-point rounding increment for a right shift by `d`, per `vxrm`
/// (0=rnu, 1=rne, 2=rdn, 3=rod). `bits` are the low bits of the value being
/// shifted (sign is irrelevant — only the discarded low bits matter).
#[inline]
fn round_incr(bits: u128, d: u32, vxrm: u64) -> u128 {
    if d == 0 {
        return 0;
    }
    let bit = |i: u32| (bits >> i) & 1;
    let lown = |n: u32| bits & ((1u128 << n) - 1) != 0;
    match vxrm {
        0 => bit(d - 1), // round-to-nearest-up
        1 => bit(d - 1) & (bit(d) | if d >= 2 && lown(d - 1) { 1 } else { 0 }), // round-to-nearest-even
        2 => 0,                                          // round-down (truncate)
        _ => (1 - bit(d)) & if lown(d) { 1 } else { 0 }, // round-to-odd
    }
}

/// Per-element high multiply (unsigned/signed/signed-unsigned) at `bits` width.
#[inline]
fn vmulh_u(a: u64, b: u64, bits: u32) -> u64 {
    ((a as u128).wrapping_mul(b as u128) >> bits) as u64
}
#[inline]
fn vmulh_s(a: u64, b: u64, eb: usize, bits: u32) -> u64 {
    let p = (sext_sew(a, eb) as i128).wrapping_mul(sext_sew(b, eb) as i128);
    (p >> bits) as u64
}
#[inline]
fn vmulh_su(a: u64, b: u64, eb: usize, bits: u32) -> u64 {
    let p = (sext_sew(a, eb) as i128).wrapping_mul(b as i128);
    (p >> bits) as u64
}
/// Per-element signed divide / remainder at SEW with M-extension corner cases.
#[inline]
fn vdiv_sew(a: u64, b: u64, eb: usize, bits: u32, rem: bool) -> u64 {
    let (sa, sb) = (sext_sew(a, eb), sext_sew(b, eb));
    let min = -1i64 << (bits - 1);
    if sb == 0 {
        if rem { sa as u64 } else { -1i64 as u64 }
    } else if sa == min && sb == -1 {
        if rem { 0 } else { min as u64 }
    } else if rem {
        (sa % sb) as u64
    } else {
        (sa / sb) as u64
    }
}

/// Soft-float format for a vector element width (2/4/8 bytes -> F16/F32/F64).
#[inline]
pub(super) fn fmt_eb(eb: usize) -> rax_model_riscv::float::Fmt {
    match eb {
        2 => rax_model_riscv::float::F16,
        4 => rax_model_riscv::float::F32,
        _ => rax_model_riscv::float::F64,
    }
}

/// Per-element vector floating-point binary op at element width `eb`.
/// Reverse ops (`Vfrsub`/`Vfrdiv`) swap the operand order.
fn vfp_bin(op: Op, eb: usize, a: u64, b: u64, rm: RoundingMode, flags: &mut u32) -> u64 {
    use rax_model_riscv::float as ff;
    let (x, y) = match op {
        Op::Vfrsub | Op::Vfrdiv => (b, a),
        _ => (a, b),
    };
    match op {
        Op::Vfadd => match eb {
            2 => ff::sf_add(ff::F16, x, y, rm, flags),
            4 => ff::add(
                f32::from_bits(x as u32),
                f32::from_bits(y as u32),
                rm,
                flags,
            )
            .to_bits() as u64,
            _ => ff::add(f64::from_bits(x), f64::from_bits(y), rm, flags).to_bits(),
        },
        Op::Vfsub | Op::Vfrsub => match eb {
            2 => ff::sf_sub(ff::F16, x, y, rm, flags),
            4 => ff::sub(
                f32::from_bits(x as u32),
                f32::from_bits(y as u32),
                rm,
                flags,
            )
            .to_bits() as u64,
            _ => ff::sub(f64::from_bits(x), f64::from_bits(y), rm, flags).to_bits(),
        },
        Op::Vfmul => ff::sf_mul(fmt_eb(eb), x, y, rm, flags),
        Op::Vfdiv | Op::Vfrdiv => ff::sf_div(fmt_eb(eb), x, y, rm, flags),
        Op::Vfmin => match eb {
            2 => ff::fmin_h(x as u16, y as u16, flags) as u64,
            4 => {
                ff::fmin(f32::from_bits(x as u32), f32::from_bits(y as u32), flags).to_bits() as u64
            }
            _ => ff::fmin(f64::from_bits(x), f64::from_bits(y), flags).to_bits(),
        },
        Op::Vfmax => match eb {
            2 => ff::fmax_h(x as u16, y as u16, flags) as u64,
            4 => {
                ff::fmax(f32::from_bits(x as u32), f32::from_bits(y as u32), flags).to_bits() as u64
            }
            _ => ff::fmax(f64::from_bits(x), f64::from_bits(y), flags).to_bits(),
        },
        Op::Vfsgnj | Op::Vfsgnjn | Op::Vfsgnjx => {
            let sb = 1u64 << (eb * 8 - 1);
            let sign = match op {
                Op::Vfsgnj => y & sb,
                Op::Vfsgnjn => !y & sb,
                _ => (x ^ y) & sb,
            };
            (x & (sb - 1)) | sign
        }
        _ => unreachable!(),
    }
}

/// Per-element vector fused multiply-add. `src` is vs1[i] (vv) or the f[rs1]
/// scalar (vf); the multiplicand/addend roles of vs2/vd and the product/sum
/// signs follow the eight macc/madd variants.
fn vfp_fma(
    op: Op,
    eb: usize,
    src: u64,
    vs2: u64,
    vd: u64,
    rm: RoundingMode,
    flags: &mut u32,
) -> u64 {
    let neg = |x: u64| x ^ (1u64 << (eb * 8 - 1));
    let (a, b, c) = match op {
        // accumulator forms: product = src * vs2, addend = vd
        Op::Vfmacc => (src, vs2, vd),
        Op::Vfnmacc => (neg(src), vs2, neg(vd)),
        Op::Vfmsac => (src, vs2, neg(vd)),
        Op::Vfnmsac => (neg(src), vs2, vd),
        // multiplicand forms: product = src * vd, addend = vs2
        Op::Vfmadd => (src, vd, vs2),
        Op::Vfnmadd => (neg(src), vd, neg(vs2)),
        Op::Vfmsub => (src, vd, neg(vs2)),
        Op::Vfnmsub => (neg(src), vd, vs2),
        _ => unreachable!(),
    };
    rax_model_riscv::float::sf_fma(fmt_eb(eb), a, b, c, rm, flags)
}

/// Per-element vector floating-point compare; returns the mask bit.
fn vfp_cmp(op: Op, eb: usize, a: u64, b: u64, flags: &mut u32) -> bool {
    use rax_model_riscv::float as ff;
    // gt/ge reuse lt/le with swapped operands.
    let (x, y) = match op {
        Op::Vmfgt | Op::Vmfge => (b, a),
        _ => (a, b),
    };
    let eq = |f: &mut u32| match eb {
        2 => ff::feq_h(x as u16, y as u16, f),
        4 => ff::feq(f32::from_bits(x as u32), f32::from_bits(y as u32), f),
        _ => ff::feq(f64::from_bits(x), f64::from_bits(y), f),
    };
    let lt = |f: &mut u32| match eb {
        2 => ff::flt_h(x as u16, y as u16, f),
        4 => ff::flt(f32::from_bits(x as u32), f32::from_bits(y as u32), f),
        _ => ff::flt(f64::from_bits(x), f64::from_bits(y), f),
    };
    let le = |f: &mut u32| match eb {
        2 => ff::fle_h(x as u16, y as u16, f),
        4 => ff::fle(f32::from_bits(x as u32), f32::from_bits(y as u32), f),
        _ => ff::fle(f64::from_bits(x), f64::from_bits(y), f),
    };
    match op {
        Op::Vmfeq => eq(flags),
        Op::Vmfne => !eq(flags),
        Op::Vmflt | Op::Vmfgt => lt(flags),
        Op::Vmfle | Op::Vmfge => le(flags),
        _ => unreachable!(),
    }
}
