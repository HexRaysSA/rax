//! RVV memory operations and precise `vstart` publication.

use super::{Insn, Op, Trap, VLENB, VectorUnit};

#[inline]
fn encoded_width(insn: &Insn) -> Result<usize, Trap> {
    match insn.funct3 {
        0 => Ok(1),
        5 => Ok(2),
        6 => Ok(4),
        7 => Ok(8),
        _ => Err(Trap::illegal(insn.raw)),
    }
}

impl VectorUnit<'_> {
    fn vector_read(&mut self, element: usize, addr: u64, buf: &mut [u8]) -> Result<(), Trap> {
        if let Err(trap) = self.memory.load(addr, buf) {
            self.vstart = element as u64;
            return Err(trap);
        }
        Ok(())
    }

    fn vector_write(&mut self, element: usize, addr: u64, data: &[u8]) -> Result<(), Trap> {
        if let Err(trap) = self.memory.store(addr, data) {
            self.vstart = element as u64;
            return Err(trap);
        }
        Ok(())
    }

    pub(super) fn exec_vector_memory(
        &mut self,
        insn: &Insn,
        vm: bool,
        vd: u8,
        vstart: usize,
        vl: usize,
    ) -> Result<(), Trap> {
        match insn.op {
            Op::Vle | Op::Vse => {
                let eb = encoded_width(insn)?;
                let base = self.x(insn.rs1) & self.xmask();
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let addr = base.wrapping_add((e * eb) as u64) & self.xmask();
                    if insn.op == Op::Vle {
                        let mut buf = [0u8; 8];
                        self.vector_read(e, addr, &mut buf[..eb])?;
                        self.set_velem(vd, e, eb, u64::from_le_bytes(buf));
                    } else {
                        let val = self.velem(vd, e, eb);
                        self.vector_write(e, addr, &val.to_le_bytes()[..eb])?;
                    }
                }
            }
            Op::Vlse | Op::Vsse => {
                let eb = encoded_width(insn)?;
                let base = self.x(insn.rs1) & self.xmask();
                let stride = self.x(insn.rs2) as i64;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let addr =
                        base.wrapping_add((e as i64).wrapping_mul(stride) as u64) & self.xmask();
                    if insn.op == Op::Vlse {
                        let mut buf = [0u8; 8];
                        self.vector_read(e, addr, &mut buf[..eb])?;
                        self.set_velem(vd, e, eb, u64::from_le_bytes(buf));
                    } else {
                        let val = self.velem(vd, e, eb);
                        self.vector_write(e, addr, &val.to_le_bytes()[..eb])?;
                    }
                }
            }
            Op::Vlxei | Op::Vsxei => {
                let ieb = encoded_width(insn)?;
                let eb = self.sew_bytes();
                let base = self.x(insn.rs1) & self.xmask();
                // A non-segment indexed load may legally overlap its index
                // group under the general mixed-EEW rules. Preserve the
                // original indices before destination writes begin.
                let indices = (insn.op == Op::Vlxei).then(|| self.vector_snapshot());
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let index = indices.as_ref().map_or_else(
                        || self.velem(insn.rs2, e, ieb),
                        |snapshot| Self::snapshot_velem(snapshot, insn.rs2, e, ieb),
                    );
                    let addr = base.wrapping_add(index) & self.xmask();
                    if insn.op == Op::Vlxei {
                        let mut buf = [0u8; 8];
                        self.vector_read(e, addr, &mut buf[..eb])?;
                        self.set_velem(vd, e, eb, u64::from_le_bytes(buf));
                    } else {
                        let val = self.velem(vd, e, eb);
                        self.vector_write(e, addr, &val.to_le_bytes()[..eb])?;
                    }
                }
            }
            Op::Vleff => {
                let eb = encoded_width(insn)?;
                let base = self.x(insn.rs1) & self.xmask();
                let mut new_vl = vl;
                for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let addr = base.wrapping_add((e * eb) as u64) & self.xmask();
                    let mut buf = [0u8; 8];
                    match self.memory.load(addr, &mut buf[..eb]) {
                        Ok(()) => self.set_velem(vd, e, eb, u64::from_le_bytes(buf)),
                        Err(trap) if e == 0 => {
                            self.vstart = 0;
                            return Err(trap);
                        }
                        Err(_) => {
                            new_vl = e;
                            break;
                        }
                    }
                }
                self.vl = new_vl as u64;
            }
            Op::Vlseg | Op::Vsseg => {
                let nf = ((insn.raw >> 29) & 7) as usize + 1;
                let mop = (insn.raw >> 26) & 3;
                let is_load = insn.op == Op::Vlseg;
                let width = encoded_width(insn)?;
                let indexed = mop == 0b01 || mop == 0b11;
                let fault_only_first =
                    is_load && mop == 0b00 && ((insn.raw >> 20) & 0x1f) == 0b10000;
                let eb = if indexed { self.sew_bytes() } else { width };

                let sew_bits = 8u32 << ((self.vtype >> 3) & 0x7);
                let eew_bits = if indexed {
                    sew_bits
                } else {
                    (width as u32) * 8
                };
                let (lmul_n, lmul_d): (u32, u32) = match self.vtype & 0x7 {
                    0 => (1, 1),
                    1 => (2, 1),
                    2 => (4, 1),
                    3 => (8, 1),
                    5 => (1, 8),
                    6 => (1, 4),
                    7 => (1, 2),
                    _ => (1, 1),
                };
                let emul_regs = ((eew_bits * lmul_n) / (sew_bits * lmul_d)).max(1) as usize;
                if emul_regs > 8 || nf * emul_regs > 8 || vd as usize + nf * emul_regs > 32 {
                    return Err(Trap::illegal(insn.raw));
                }

                let base = self.x(insn.rs1) & self.xmask();
                let stride = self.x(insn.rs2) as i64;
                let mut new_vl = vl;
                'elements: for e in vstart..vl {
                    if !vm && !self.vmask_bit(e) {
                        continue;
                    }
                    let elem_base = match mop {
                        0b00 => base.wrapping_add((e * nf * eb) as u64),
                        0b10 => base.wrapping_add((e as i64).wrapping_mul(stride) as u64),
                        _ => base.wrapping_add(self.velem(insn.rs2, e, width)),
                    } & self.xmask();
                    for f in 0..nf {
                        let addr = elem_base.wrapping_add((f * eb) as u64) & self.xmask();
                        let reg = (vd as usize + f * emul_regs) as u8;
                        if is_load {
                            let mut buf = [0u8; 8];
                            if fault_only_first {
                                if let Err(trap) = self.memory.load(addr, &mut buf[..eb]) {
                                    if e == 0 {
                                        self.vstart = 0;
                                        return Err(trap);
                                    }
                                    new_vl = e;
                                    break 'elements;
                                }
                            } else {
                                self.vector_read(e, addr, &mut buf[..eb])?;
                            }
                            self.set_velem(reg, e, eb, u64::from_le_bytes(buf));
                        } else {
                            let val = self.velem(reg, e, eb);
                            self.vector_write(e, addr, &val.to_le_bytes()[..eb])?;
                        }
                    }
                }
                if fault_only_first {
                    self.vl = new_vl as u64;
                }
            }
            Op::Vlm | Op::Vsm => {
                // Mask transfers use byte-sized elements and vstart is a byte
                // index into their effective length ceil(vl/8).
                if !vm {
                    return Err(Trap::illegal(insn.raw));
                }
                let base = self.x(insn.rs1) & self.xmask();
                let evl = vl.div_ceil(8);
                for e in vstart..evl {
                    let addr = base.wrapping_add(e as u64) & self.xmask();
                    if insn.op == Op::Vlm {
                        let mut buf = [0u8; 1];
                        self.vector_read(e, addr, &mut buf)?;
                        self.set_velem(vd, e, 1, u64::from(buf[0]));
                    } else {
                        let val = self.velem(vd, e, 1);
                        self.vector_write(e, addr, &[val as u8])?;
                    }
                }
            }
            Op::Vlre | Op::Vsre => {
                // Whole-register transfers ignore vtype/vl. vstart indexes
                // encoded-EEW elements in the independent effective length.
                let eb = encoded_width(insn)?;
                let nreg = ((insn.raw >> 29) & 7) as usize + 1;
                if !vm
                    || !matches!(nreg, 1 | 2 | 4 | 8)
                    || vd as usize % nreg != 0
                    || vd as usize + nreg > 32
                {
                    return Err(Trap::illegal(insn.raw));
                }
                let base = self.x(insn.rs1) & self.xmask();
                let evl = nreg * VLENB as usize / eb;
                for e in vstart..evl {
                    let addr = base.wrapping_add((e * eb) as u64) & self.xmask();
                    if insn.op == Op::Vlre {
                        let mut buf = [0u8; 8];
                        self.vector_read(e, addr, &mut buf[..eb])?;
                        self.set_velem(vd, e, eb, u64::from_le_bytes(buf));
                    } else {
                        let val = self.velem(vd, e, eb);
                        self.vector_write(e, addr, &val.to_le_bytes()[..eb])?;
                    }
                }
            }
            _ => return Err(Trap::illegal(insn.raw)),
        }
        Ok(())
    }
}
