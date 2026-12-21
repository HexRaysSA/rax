//! VEX mask extraction and masked memory transfers.

use crate::error::Result;
use crate::isa::x86_64::cpu::{InsnContext, X86_64Vcpu};
use crate::vm::vcpu::VcpuExit;

impl X86_64Vcpu {
    pub(in crate::isa::x86_64) fn execute_vex_movmskp(
        &mut self,
        ctx: &mut InsnContext,
        vex_pp: u8,
        vex_l: u8,
    ) -> Result<Option<VcpuExit>> {
        let (reg, rm, is_memory, _, _) = self.decode_modrm(ctx)?;
        if is_memory {
            return self.inject_undefined_instruction();
        }

        let xmm_src = rm as usize;
        let mut result = 0u64;

        if vex_pp == 0 {
            // VMOVMSKPS: extract sign bits of singles
            let lo = self.regs.xmm[xmm_src][0];
            let hi = self.regs.xmm[xmm_src][1];

            result |= ((lo >> 31) & 1) as u64;
            result |= ((lo >> 63) & 1) << 1;
            result |= ((hi >> 31) & 1) << 2;
            result |= ((hi >> 63) & 1) << 3;

            if vex_l == 1 {
                let hi2 = self.regs.ymm_high[xmm_src][0];
                let hi3 = self.regs.ymm_high[xmm_src][1];

                result |= ((hi2 >> 31) & 1) << 4;
                result |= ((hi2 >> 63) & 1) << 5;
                result |= ((hi3 >> 31) & 1) << 6;
                result |= ((hi3 >> 63) & 1) << 7;
            }
        } else {
            // VMOVMSKPD: extract sign bits of doubles
            let lo = self.regs.xmm[xmm_src][0];
            let hi = self.regs.xmm[xmm_src][1];

            result |= ((lo >> 63) & 1) as u64;
            result |= ((hi >> 63) & 1) << 1;

            if vex_l == 1 {
                let hi2 = self.regs.ymm_high[xmm_src][0];
                let hi3 = self.regs.ymm_high[xmm_src][1];

                result |= ((hi2 >> 63) & 1) << 2;
                result |= ((hi3 >> 63) & 1) << 3;
            }
        }

        self.set_reg(reg, result, 4);

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    pub(in crate::isa::x86_64) fn execute_vex_pmovmskb(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vvvv: u8,
    ) -> Result<Option<VcpuExit>> {
        if vvvv != 0 {
            return self.inject_undefined_instruction();
        }
        let (reg, rm, is_memory, addr, _) = self.decode_modrm(ctx)?;
        let xmm_src = rm as usize;
        let mut result = 0u64;

        if vex_l == 0 {
            let mut bytes = [0u8; 16];
            if is_memory {
                for i in 0..16 {
                    bytes[i] = self.read_mem(addr + i as u64, 1)? as u8;
                }
            } else {
                bytes[0..8].copy_from_slice(&self.regs.xmm[xmm_src][0].to_le_bytes());
                bytes[8..16].copy_from_slice(&self.regs.xmm[xmm_src][1].to_le_bytes());
            }
            for i in 0..16 {
                if (bytes[i] & 0x80) != 0 {
                    result |= 1u64 << i;
                }
            }
        } else {
            let mut bytes = [0u8; 32];
            if is_memory {
                for i in 0..32 {
                    bytes[i] = self.read_mem(addr + i as u64, 1)? as u8;
                }
            } else {
                bytes[0..8].copy_from_slice(&self.regs.xmm[xmm_src][0].to_le_bytes());
                bytes[8..16].copy_from_slice(&self.regs.xmm[xmm_src][1].to_le_bytes());
                bytes[16..24].copy_from_slice(&self.regs.ymm_high[xmm_src][0].to_le_bytes());
                bytes[24..32].copy_from_slice(&self.regs.ymm_high[xmm_src][1].to_le_bytes());
            }
            for i in 0..32 {
                if (bytes[i] & 0x80) != 0 {
                    result |= 1u64 << i;
                }
            }
        }

        self.set_reg(reg, result, 4);
        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    pub(in crate::isa::x86_64) fn execute_vex_pmaskmov(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vex_w: u8,
        vvvv: u8,
        opcode: u8,
    ) -> Result<Option<VcpuExit>> {
        let (reg, rm, is_memory, addr, _) = self.decode_modrm(ctx)?;
        if !is_memory {
            return self.inject_undefined_instruction();
        }
        let mask_reg = vvvv as usize;
        let elem_size = if vex_w == 0 { 4 } else { 8 };

        if opcode == 0x8C {
            // Load form: reg = dest, vvvv = mask, rm = memory
            let xmm_dst = reg as usize;
            if elem_size == 4 {
                let mut lo = 0u64;
                let mut hi = 0u64;
                for i in 0..2 {
                    let mask = (self.regs.xmm[mask_reg][0] >> (i * 32)) as u32;
                    let val = if (mask & 0x8000_0000) != 0 {
                        self.read_mem(addr + (i * 4) as u64, 4)? as u32
                    } else {
                        0
                    };
                    lo |= (val as u64) << (i * 32);
                }
                for i in 0..2 {
                    let mask = (self.regs.xmm[mask_reg][1] >> (i * 32)) as u32;
                    let val = if (mask & 0x8000_0000) != 0 {
                        self.read_mem(addr + ((i + 2) * 4) as u64, 4)? as u32
                    } else {
                        0
                    };
                    hi |= (val as u64) << (i * 32);
                }
                self.regs.xmm[xmm_dst][0] = lo;
                self.regs.xmm[xmm_dst][1] = hi;

                if vex_l == 1 {
                    let mut hi2 = 0u64;
                    let mut hi3 = 0u64;
                    for i in 0..2 {
                        let mask = (self.regs.ymm_high[mask_reg][0] >> (i * 32)) as u32;
                        let val = if (mask & 0x8000_0000) != 0 {
                            self.read_mem(addr + ((i + 4) * 4) as u64, 4)? as u32
                        } else {
                            0
                        };
                        hi2 |= (val as u64) << (i * 32);
                    }
                    for i in 0..2 {
                        let mask = (self.regs.ymm_high[mask_reg][1] >> (i * 32)) as u32;
                        let val = if (mask & 0x8000_0000) != 0 {
                            self.read_mem(addr + ((i + 6) * 4) as u64, 4)? as u32
                        } else {
                            0
                        };
                        hi3 |= (val as u64) << (i * 32);
                    }
                    self.regs.ymm_high[xmm_dst][0] = hi2;
                    self.regs.ymm_high[xmm_dst][1] = hi3;
                } else {
                    self.regs.ymm_high[xmm_dst][0] = 0;
                    self.regs.ymm_high[xmm_dst][1] = 0;
                }
            } else {
                let mut lo = 0u64;
                let mut hi = 0u64;
                for i in 0..2 {
                    let mask = self.regs.xmm[mask_reg][i] >> 63;
                    let val = if mask != 0 {
                        self.read_mem(addr + (i * 8) as u64, 8)?
                    } else {
                        0
                    };
                    if i == 0 {
                        lo = val;
                    } else {
                        hi = val;
                    }
                }
                self.regs.xmm[xmm_dst][0] = lo;
                self.regs.xmm[xmm_dst][1] = hi;

                if vex_l == 1 {
                    let mut hi2 = 0u64;
                    let mut hi3 = 0u64;
                    for i in 0..2 {
                        let mask = self.regs.ymm_high[mask_reg][i] >> 63;
                        let val = if mask != 0 {
                            self.read_mem(addr + ((i + 2) * 8) as u64, 8)?
                        } else {
                            0
                        };
                        if i == 0 {
                            hi2 = val;
                        } else {
                            hi3 = val;
                        }
                    }
                    self.regs.ymm_high[xmm_dst][0] = hi2;
                    self.regs.ymm_high[xmm_dst][1] = hi3;
                } else {
                    self.regs.ymm_high[xmm_dst][0] = 0;
                    self.regs.ymm_high[xmm_dst][1] = 0;
                }
            }
        } else {
            // Store form: rm = memory dest, reg = source, vvvv = mask
            let xmm_src = reg as usize;
            if elem_size == 4 {
                for i in 0..2 {
                    let mask = (self.regs.xmm[mask_reg][0] >> (i * 32)) as u32;
                    if (mask & 0x8000_0000) != 0 {
                        let val = (self.regs.xmm[xmm_src][0] >> (i * 32)) as u32;
                        self.write_mem(addr + (i * 4) as u64, val as u64, 4)?;
                    }
                }
                for i in 0..2 {
                    let mask = (self.regs.xmm[mask_reg][1] >> (i * 32)) as u32;
                    if (mask & 0x8000_0000) != 0 {
                        let val = (self.regs.xmm[xmm_src][1] >> (i * 32)) as u32;
                        self.write_mem(addr + ((i + 2) * 4) as u64, val as u64, 4)?;
                    }
                }
                if vex_l == 1 {
                    for i in 0..2 {
                        let mask = (self.regs.ymm_high[mask_reg][0] >> (i * 32)) as u32;
                        if (mask & 0x8000_0000) != 0 {
                            let val = (self.regs.ymm_high[xmm_src][0] >> (i * 32)) as u32;
                            self.write_mem(addr + ((i + 4) * 4) as u64, val as u64, 4)?;
                        }
                    }
                    for i in 0..2 {
                        let mask = (self.regs.ymm_high[mask_reg][1] >> (i * 32)) as u32;
                        if (mask & 0x8000_0000) != 0 {
                            let val = (self.regs.ymm_high[xmm_src][1] >> (i * 32)) as u32;
                            self.write_mem(addr + ((i + 6) * 4) as u64, val as u64, 4)?;
                        }
                    }
                }
            } else {
                for i in 0..2 {
                    let mask = self.regs.xmm[mask_reg][i] >> 63;
                    if mask != 0 {
                        let val = self.regs.xmm[xmm_src][i];
                        self.write_mem(addr + (i * 8) as u64, val, 8)?;
                    }
                }
                if vex_l == 1 {
                    for i in 0..2 {
                        let mask = self.regs.ymm_high[mask_reg][i] >> 63;
                        if mask != 0 {
                            let val = self.regs.ymm_high[xmm_src][i];
                            self.write_mem(addr + ((i + 2) * 8) as u64, val, 8)?;
                        }
                    }
                }
            }
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }

    pub(in crate::isa::x86_64) fn execute_vex_maskmov_fp(
        &mut self,
        ctx: &mut InsnContext,
        vex_l: u8,
        vvvv: u8,
        opcode: u8,
    ) -> Result<Option<VcpuExit>> {
        let (reg, rm, is_memory, addr, _) = self.decode_modrm(ctx)?;
        if !is_memory {
            return self.inject_undefined_instruction();
        }
        let mask_reg = vvvv as usize;
        let is_ps = opcode == 0x2C || opcode == 0x2E;
        let is_load = opcode == 0x2C || opcode == 0x2D;

        if is_ps {
            let count = if vex_l == 1 { 8 } else { 4 };
            let mut mask = [0u32; 8];
            let mask_lo = self.regs.xmm[mask_reg][0];
            let mask_hi = self.regs.xmm[mask_reg][1];
            mask[0] = mask_lo as u32;
            mask[1] = (mask_lo >> 32) as u32;
            mask[2] = mask_hi as u32;
            mask[3] = (mask_hi >> 32) as u32;
            if vex_l == 1 {
                let mask_hi2 = self.regs.ymm_high[mask_reg][0];
                let mask_hi3 = self.regs.ymm_high[mask_reg][1];
                mask[4] = mask_hi2 as u32;
                mask[5] = (mask_hi2 >> 32) as u32;
                mask[6] = mask_hi3 as u32;
                mask[7] = (mask_hi3 >> 32) as u32;
            }

            if is_load {
                let mut dst = [0u32; 8];
                for i in 0..count {
                    if (mask[i] & 0x8000_0000) != 0 {
                        dst[i] = self.read_mem(addr + (i * 4) as u64, 4)? as u32;
                    }
                }
                let xmm_dst = reg as usize;
                self.regs.xmm[xmm_dst][0] = (dst[0] as u64) | ((dst[1] as u64) << 32);
                self.regs.xmm[xmm_dst][1] = (dst[2] as u64) | ((dst[3] as u64) << 32);
                if vex_l == 1 {
                    self.regs.ymm_high[xmm_dst][0] = (dst[4] as u64) | ((dst[5] as u64) << 32);
                    self.regs.ymm_high[xmm_dst][1] = (dst[6] as u64) | ((dst[7] as u64) << 32);
                } else {
                    self.regs.ymm_high[xmm_dst][0] = 0;
                    self.regs.ymm_high[xmm_dst][1] = 0;
                }
            } else {
                let xmm_src = reg as usize;
                let mut src = [0u32; 8];
                let lo = self.regs.xmm[xmm_src][0];
                let hi = self.regs.xmm[xmm_src][1];
                src[0] = lo as u32;
                src[1] = (lo >> 32) as u32;
                src[2] = hi as u32;
                src[3] = (hi >> 32) as u32;
                if vex_l == 1 {
                    let hi2 = self.regs.ymm_high[xmm_src][0];
                    let hi3 = self.regs.ymm_high[xmm_src][1];
                    src[4] = hi2 as u32;
                    src[5] = (hi2 >> 32) as u32;
                    src[6] = hi3 as u32;
                    src[7] = (hi3 >> 32) as u32;
                }
                for i in 0..count {
                    if (mask[i] & 0x8000_0000) != 0 {
                        self.write_mem(addr + (i * 4) as u64, src[i] as u64, 4)?;
                    }
                }
            }
        } else {
            let count = if vex_l == 1 { 4 } else { 2 };
            let mut mask = [0u64; 4];
            mask[0] = self.regs.xmm[mask_reg][0];
            mask[1] = self.regs.xmm[mask_reg][1];
            if vex_l == 1 {
                mask[2] = self.regs.ymm_high[mask_reg][0];
                mask[3] = self.regs.ymm_high[mask_reg][1];
            }

            if is_load {
                let mut dst = [0u64; 4];
                for i in 0..count {
                    if (mask[i] >> 63) != 0 {
                        dst[i] = self.read_mem(addr + (i * 8) as u64, 8)?;
                    }
                }
                let xmm_dst = reg as usize;
                self.regs.xmm[xmm_dst][0] = dst[0];
                self.regs.xmm[xmm_dst][1] = dst[1];
                if vex_l == 1 {
                    self.regs.ymm_high[xmm_dst][0] = dst[2];
                    self.regs.ymm_high[xmm_dst][1] = dst[3];
                } else {
                    self.regs.ymm_high[xmm_dst][0] = 0;
                    self.regs.ymm_high[xmm_dst][1] = 0;
                }
            } else {
                let xmm_src = reg as usize;
                let mut src = [0u64; 4];
                src[0] = self.regs.xmm[xmm_src][0];
                src[1] = self.regs.xmm[xmm_src][1];
                if vex_l == 1 {
                    src[2] = self.regs.ymm_high[xmm_src][0];
                    src[3] = self.regs.ymm_high[xmm_src][1];
                }
                for i in 0..count {
                    if (mask[i] >> 63) != 0 {
                        self.write_mem(addr + (i * 8) as u64, src[i], 8)?;
                    }
                }
            }
        }

        self.regs.rip += ctx.cursor as u64;
        Ok(None)
    }
}
