//! VEX compare instruction implementations.

use crate::error::Result;
use crate::vm::vcpu::VcpuExit;

use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::isa::x86_64::flags;

impl X86_64Vcpu {
    fn execute_vex_comis_common(
        &mut self,
        ctx: &mut InsnContext,
        vex_pp: u8,
    ) -> Result<Option<VcpuExit>> {
        let (reg, rm, is_memory, addr, _) = self.decode_modrm(ctx)?;
        let xmm_dst = reg as usize;

        let (unordered, greater, less) = if vex_pp == 1 {
            let a = f64::from_bits(self.regs.xmm[xmm_dst][0]);
            let b = if is_memory {
                f64::from_bits(self.read_mem(addr, 8)?)
            } else {
                f64::from_bits(self.regs.xmm[rm as usize][0])
            };
            (a.is_nan() || b.is_nan(), a > b, a < b)
        } else {
            let a = f32::from_bits(self.regs.xmm[xmm_dst][0] as u32);
            let b = if is_memory {
                f32::from_bits(self.read_mem(addr, 4)? as u32)
            } else {
                f32::from_bits(self.regs.xmm[rm as usize][0] as u32)
            };
            (a.is_nan() || b.is_nan(), a > b, a < b)
        };

        // Clear lazy flags before setting flags directly
        self.clear_lazy_flags();

        let clear_mask = flags::bits::ZF
            | flags::bits::PF
            | flags::bits::CF
            | flags::bits::OF
            | flags::bits::AF
            | flags::bits::SF;
        self.regs.rflags &= !clear_mask;

        if unordered {
            self.regs.rflags |= flags::bits::ZF | flags::bits::PF | flags::bits::CF;
        } else if greater {
            // ZF=PF=CF=0
        } else if less {
            self.regs.rflags |= flags::bits::CF;
        } else {
            self.regs.rflags |= flags::bits::ZF;
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    pub(in crate::isa::x86_64) fn execute_vex_comis(
        &mut self,
        ctx: &mut InsnContext,
        vex_pp: u8,
    ) -> Result<Option<VcpuExit>> {
        self.execute_vex_comis_common(ctx, vex_pp)
    }

    pub(in crate::isa::x86_64) fn execute_vex_ucomis(
        &mut self,
        ctx: &mut InsnContext,
        vex_pp: u8,
    ) -> Result<Option<VcpuExit>> {
        self.execute_vex_comis_common(ctx, vex_pp)
    }

    pub(in crate::isa::x86_64) fn execute_vex_vtest(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vvvv: u8,
        opcode: u8,
    ) -> Result<Option<VcpuExit>> {
        if vvvv != 0 {
            return self.inject_undefined_instruction();
        }
        let (reg, rm, is_memory, addr, _) = self.decode_modrm(ctx)?;
        let xmm_src1 = reg as usize;
        let lane_bits = if opcode == 0x0E { 32 } else { 64 };
        let lane_count = match (lane_bits, vex_l) {
            (32, 1) => 8,
            (32, _) => 4,
            (64, 1) => 4,
            _ => 2,
        };
        let reg_sign_mask = |vcpu: &X86_64Vcpu, reg: usize| -> u32 {
            let mut mask = 0u32;
            for lane in 0..lane_count {
                let (qword, sign_bit) = if lane_bits == 32 {
                    let qword = if lane < 4 {
                        vcpu.regs.xmm[reg][lane / 2]
                    } else {
                        vcpu.regs.ymm_high[reg][(lane - 4) / 2]
                    };
                    (qword, 31 + 32 * (lane & 1))
                } else {
                    let qword = if lane < 2 {
                        vcpu.regs.xmm[reg][lane]
                    } else {
                        vcpu.regs.ymm_high[reg][lane - 2]
                    };
                    (qword, 63)
                };
                if (qword >> sign_bit) & 1 != 0 {
                    mask |= 1u32 << lane;
                }
            }
            mask
        };
        let mask1 = reg_sign_mask(self, xmm_src1);
        let mask2 = if is_memory {
            let mut mask = 0u32;
            for lane in 0..lane_count {
                let val = if lane_bits == 32 {
                    self.read_mem(addr + (lane * 4) as u64, 4)?
                } else {
                    self.read_mem(addr + (lane * 8) as u64, 8)?
                };
                let sign_set = if lane_bits == 32 {
                    (val & 0x8000_0000) != 0
                } else {
                    ((val >> 63) & 1) != 0
                };
                if sign_set {
                    mask |= 1u32 << lane;
                }
            }
            mask
        } else {
            reg_sign_mask(self, rm as usize)
        };
        let and_result = mask1 & mask2;
        let andn_result = mask2 & !mask1;

        // Clear lazy flags before setting flags directly
        self.clear_lazy_flags();

        self.regs.rflags &= !(flags::bits::AF
            | flags::bits::OF
            | flags::bits::PF
            | flags::bits::SF
            | flags::bits::ZF
            | flags::bits::CF);
        if and_result == 0 {
            self.regs.rflags |= flags::bits::ZF;
        }
        if andn_result == 0 {
            self.regs.rflags |= flags::bits::CF;
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    /// Packed and scalar floating-point comparisons.
    pub(in crate::isa::x86_64) fn execute_vex_cmp(
        &mut self,
        ctx: &mut InsnContext,
        vex_pp: u8,
        vex_l: u8,
        vvvv: u8,
    ) -> Result<Option<VcpuExit>> {
        let (reg, rm, is_memory, addr, _) = self.decode_modrm(ctx)?;
        let imm8 = ctx.consume_u8()?;
        let xmm_dst = reg as usize;
        let xmm_src1 = vvvv as usize;

        match vex_pp {
            0 => {
                // VCMPPS - packed single
                let (src2_lo, src2_hi) = if is_memory {
                    (self.read_mem(addr, 8)?, self.read_mem(addr + 8, 8)?)
                } else {
                    (self.regs.xmm[rm as usize][0], self.regs.xmm[rm as usize][1])
                };
                let src1_lo = self.regs.xmm[xmm_src1][0];
                let src1_hi = self.regs.xmm[xmm_src1][1];

                let r0 = if self.cmp_predicate_f32(
                    f32::from_bits(src1_lo as u32),
                    f32::from_bits(src2_lo as u32),
                    imm8,
                ) {
                    0xFFFFFFFFu32
                } else {
                    0
                };
                let r1 = if self.cmp_predicate_f32(
                    f32::from_bits((src1_lo >> 32) as u32),
                    f32::from_bits((src2_lo >> 32) as u32),
                    imm8,
                ) {
                    0xFFFFFFFFu32
                } else {
                    0
                };
                let r2 = if self.cmp_predicate_f32(
                    f32::from_bits(src1_hi as u32),
                    f32::from_bits(src2_hi as u32),
                    imm8,
                ) {
                    0xFFFFFFFFu32
                } else {
                    0
                };
                let r3 = if self.cmp_predicate_f32(
                    f32::from_bits((src1_hi >> 32) as u32),
                    f32::from_bits((src2_hi >> 32) as u32),
                    imm8,
                ) {
                    0xFFFFFFFFu32
                } else {
                    0
                };
                self.regs.xmm[xmm_dst][0] = r0 as u64 | ((r1 as u64) << 32);
                self.regs.xmm[xmm_dst][1] = r2 as u64 | ((r3 as u64) << 32);

                if vex_l == 1 {
                    let (src2_hi2, src2_hi3) = if is_memory {
                        (self.read_mem(addr + 16, 8)?, self.read_mem(addr + 24, 8)?)
                    } else {
                        (
                            self.regs.ymm_high[rm as usize][0],
                            self.regs.ymm_high[rm as usize][1],
                        )
                    };
                    let src1_hi2 = self.regs.ymm_high[xmm_src1][0];
                    let src1_hi3 = self.regs.ymm_high[xmm_src1][1];
                    let r4 = if self.cmp_predicate_f32(
                        f32::from_bits(src1_hi2 as u32),
                        f32::from_bits(src2_hi2 as u32),
                        imm8,
                    ) {
                        0xFFFFFFFFu32
                    } else {
                        0
                    };
                    let r5 = if self.cmp_predicate_f32(
                        f32::from_bits((src1_hi2 >> 32) as u32),
                        f32::from_bits((src2_hi2 >> 32) as u32),
                        imm8,
                    ) {
                        0xFFFFFFFFu32
                    } else {
                        0
                    };
                    let r6 = if self.cmp_predicate_f32(
                        f32::from_bits(src1_hi3 as u32),
                        f32::from_bits(src2_hi3 as u32),
                        imm8,
                    ) {
                        0xFFFFFFFFu32
                    } else {
                        0
                    };
                    let r7 = if self.cmp_predicate_f32(
                        f32::from_bits((src1_hi3 >> 32) as u32),
                        f32::from_bits((src2_hi3 >> 32) as u32),
                        imm8,
                    ) {
                        0xFFFFFFFFu32
                    } else {
                        0
                    };
                    self.regs.ymm_high[xmm_dst][0] = r4 as u64 | ((r5 as u64) << 32);
                    self.regs.ymm_high[xmm_dst][1] = r6 as u64 | ((r7 as u64) << 32);
                } else {
                    self.regs.ymm_high[xmm_dst][0] = 0;
                    self.regs.ymm_high[xmm_dst][1] = 0;
                }
            }
            1 => {
                // VCMPPD - packed double
                let (src2_lo, src2_hi) = if is_memory {
                    (self.read_mem(addr, 8)?, self.read_mem(addr + 8, 8)?)
                } else {
                    (self.regs.xmm[rm as usize][0], self.regs.xmm[rm as usize][1])
                };
                let src1_lo = self.regs.xmm[xmm_src1][0];
                let src1_hi = self.regs.xmm[xmm_src1][1];

                let r0 = if self.cmp_predicate_f64(
                    f64::from_bits(src1_lo),
                    f64::from_bits(src2_lo),
                    imm8,
                ) {
                    !0u64
                } else {
                    0
                };
                let r1 = if self.cmp_predicate_f64(
                    f64::from_bits(src1_hi),
                    f64::from_bits(src2_hi),
                    imm8,
                ) {
                    !0u64
                } else {
                    0
                };
                self.regs.xmm[xmm_dst][0] = r0;
                self.regs.xmm[xmm_dst][1] = r1;

                if vex_l == 1 {
                    let (src2_hi2, src2_hi3) = if is_memory {
                        (self.read_mem(addr + 16, 8)?, self.read_mem(addr + 24, 8)?)
                    } else {
                        (
                            self.regs.ymm_high[rm as usize][0],
                            self.regs.ymm_high[rm as usize][1],
                        )
                    };
                    let src1_hi2 = self.regs.ymm_high[xmm_src1][0];
                    let src1_hi3 = self.regs.ymm_high[xmm_src1][1];
                    let r2 = if self.cmp_predicate_f64(
                        f64::from_bits(src1_hi2),
                        f64::from_bits(src2_hi2),
                        imm8,
                    ) {
                        !0u64
                    } else {
                        0
                    };
                    let r3 = if self.cmp_predicate_f64(
                        f64::from_bits(src1_hi3),
                        f64::from_bits(src2_hi3),
                        imm8,
                    ) {
                        !0u64
                    } else {
                        0
                    };
                    self.regs.ymm_high[xmm_dst][0] = r2;
                    self.regs.ymm_high[xmm_dst][1] = r3;
                } else {
                    self.regs.ymm_high[xmm_dst][0] = 0;
                    self.regs.ymm_high[xmm_dst][1] = 0;
                }
            }
            2 => {
                // VCMPSS - scalar single
                let src2 = if is_memory {
                    f32::from_bits(self.read_mem(addr, 4)? as u32)
                } else {
                    f32::from_bits(self.regs.xmm[rm as usize][0] as u32)
                };
                let src1 = f32::from_bits(self.regs.xmm[xmm_src1][0] as u32);
                let result = if self.cmp_predicate_f32(src1, src2, imm8) {
                    0xFFFFFFFFu32
                } else {
                    0
                };
                self.regs.xmm[xmm_dst][0] =
                    (self.regs.xmm[xmm_src1][0] & !0xFFFFFFFF) | result as u64;
                self.regs.xmm[xmm_dst][1] = self.regs.xmm[xmm_src1][1];
                self.regs.ymm_high[xmm_dst][0] = 0;
                self.regs.ymm_high[xmm_dst][1] = 0;
            }
            3 => {
                // VCMPSD - scalar double
                let src2 = if is_memory {
                    f64::from_bits(self.read_mem(addr, 8)?)
                } else {
                    f64::from_bits(self.regs.xmm[rm as usize][0])
                };
                let src1 = f64::from_bits(self.regs.xmm[xmm_src1][0]);
                let result = if self.cmp_predicate_f64(src1, src2, imm8) {
                    !0u64
                } else {
                    0
                };
                self.regs.xmm[xmm_dst][0] = result;
                self.regs.xmm[xmm_dst][1] = self.regs.xmm[xmm_src1][1];
                self.regs.ymm_high[xmm_dst][0] = 0;
                self.regs.ymm_high[xmm_dst][1] = 0;
            }
            _ => unreachable!(),
        }
        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}
