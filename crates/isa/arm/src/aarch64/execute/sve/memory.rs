//! SVE contiguous, gather, scatter and first-fault memory instructions

use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::*;
use rax_model_arm::common::cpu::{ArmError, CpuExit};

/// Whether the SVE load or store `insn`, which is no prefetch, has the vector
/// Zn in place of the base register Xn or SP.
fn has_vector_base(insn: u32) -> bool {
    let (form, operation) = ((insn >> 21) & 0x3, (insn >> 13) & 0x7);
    match insn >> 25 {
        // LDNT1 of words, and LD1 and LDFF1 of words with an immediate.
        0b1000010 => {
            (form == 0b00 && operation >> 1 == 0b10) || (form == 0b01 && operation >> 2 == 1)
        }
        // The same of doublewords, and LD1Q.
        0b1100010 => form >> 1 == 0 && operation >> 2 == 1,
        // STNT1 and ST1Q, then ST1 with an immediate.
        0b1110010 => operation == 0b001 || (form >> 1 == 1 && operation == 0b101),
        _ => false,
    }
}

impl AArch64Cpu {
    /// Write the SVE first-fault register. Exposed for the differential harness.
    pub fn set_sve_ffr(&mut self, v: u32) {
        self.sve_ffr = if self.sve_vl == 256 { v } else { v & 0xffff };
    }

    /// Execute SVE load/store instructions. Currently models the contiguous
    /// LD1{B,H,W,D}/LD1S{B,H,W} and ST1{B,H,W,D} forms with a scalar base plus a
    /// VL-scaled immediate (the `_Z.P.BI_` encodings). Predication is
    /// byte-granular; loads zero inactive elements, stores skip them.
    pub(crate) fn exec_sve_ldst(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        self.with_tag_checks_of(insn, |cpu| cpu.sve_load_or_store(insn))
    }

    fn sve_load_or_store(&mut self, insn: u32) -> Result<CpuExit, ArmError> {
        // SVE prefetch (PRF*) instructions are architectural hints with no
        // register or memory effect -> no-op. They share the load/store space;
        // detect the PRF encodings (all have bit4==0) per the ARM decode.
        if (insn >> 4) & 1 == 0 {
            let b3125 = (insn >> 25) & 0x7F;
            let (b2423, b2221, b1513) =
                ((insn >> 23) & 0x3, (insn >> 21) & 0x3, (insn >> 13) & 0x7);
            let is_prf = if b3125 == 0b1000010 {
                (b2423 == 0 && (insn >> 21) & 1 == 1 && (insn >> 15) & 1 == 0)
                    || (b2221 == 0 && b1513 == 0b111)
                    || (b2423 == 0b11 && (insn >> 22) & 1 == 1 && (insn >> 15) & 1 == 0)
                    || (b2221 == 0 && b1513 == 0b110)
            } else if b3125 == 0b1100010 {
                (b2423 == 0 && b2221 == 0b11 && (insn >> 15) & 1 == 1)
                    || (b2423 == 0 && (insn >> 21) & 1 == 1 && (insn >> 15) & 1 == 0)
                    || (b2221 == 0 && b1513 == 0b111)
            } else {
                false
            };
            if is_prf {
                // Register-offset PRF[BHWD]_I.P.BR_S reserves Rm==31.
                if b3125 == 0b1000010 && b2221 == 0 && b1513 == 0b110 && (insn >> 16) & 0x1F == 31 {
                    return Ok(CpuExit::Undefined(insn));
                }
                return Ok(CpuExit::Continue);
            }
        }
        let pg = ((insn >> 10) & 0x7) as usize;
        let rn = ((insn >> 5) & 0x1F) as u8;
        let zt = (insn & 0x1F) as usize;
        let imm4 = ((((insn >> 16) & 0xF) as i32) << 28 >> 28) as i64; // signed 4-bit
        let pred = self.sve_p[pg];
        let is_store = (insn >> 30) & 1 == 1;
        let base = if has_vector_base(insn) {
            0
        } else if rn == 31 {
            self.checked_sp(if is_store {
                rax_model_arm::common::cpu::AccessType::Write
            } else {
                rax_model_arm::common::cpu::AccessType::Read
            })?
        } else {
            self.get_x(rn)
        };
        let b15_13 = (insn >> 13) & 0x7;
        // imm9 = SInt(imm9h:imm9l) for the whole-register LDR/STR forms.
        let imm9 = (((((insn >> 16) & 0x3F) << 3) | ((insn >> 10) & 0x7)) as i32) << 23 >> 23;
        let imm9 = imm9 as i64;

        // The signed immediate is scaled by the size of the whole register.
        if matches!(insn & 0xffc0_a000, 0x8580_0000 | 0xe580_0000) {
            let vector = b15_13 == 2;
            if !vector && zt >= 16 {
                return Ok(CpuExit::Undefined(insn));
            }

            let size = usize::from(self.sve_vl) / if vector { 8 } else { 64 };
            let alignment = if vector { 16 } else { 2 };
            let addr = base.wrapping_add_signed(imm9 * size as i64);
            let mut bytes = [0; 32];
            if is_store {
                if vector {
                    bytes[..16].copy_from_slice(&self.v[zt].to_le_bytes());
                    bytes[16..].copy_from_slice(&self.z_upper[zt].to_le_bytes());
                } else {
                    bytes[..4].copy_from_slice(&self.sve_p[zt].to_le_bytes());
                }
                self.write_register_bytes(addr, alignment, &bytes[..size])?;
            } else {
                self.read_register_bytes(addr, alignment, &mut bytes[..size])?;
                if vector {
                    self.v[zt] = u128::from_le_bytes(*bytes.first_chunk().unwrap());
                    self.z_upper[zt] = u128::from_le_bytes(*bytes.last_chunk().unwrap());
                } else {
                    self.sve_p[zt] = u32::from_le_bytes(*bytes.first_chunk().unwrap());
                }
            }

            return Ok(CpuExit::Continue);
        }

        // LD1R (load and replicate): 1000010 dtypeh 1 imm6 1 dtypel Pg Rn Zt.
        // Reads one element at base + imm6*mbytes, extends it to the element
        // width and broadcasts it to every active lane (zeroing the inactive).
        if insn >> 25 == 0b1000010 && (insn >> 22) & 1 == 1 && (insn >> 15) & 1 == 1 {
            let dtype = (((insn >> 23) & 0x3) << 2) | ((insn >> 13) & 0x3);
            let (esize, mbytes, signed) = sve_ld1_dtype(dtype);
            let imm6 = (insn >> 16) & 0x3F; // unsigned
            let elements = 16 / esize;
            let addr = base.wrapping_add((imm6 as u64).wrapping_mul(mbytes as u64));
            let any_active = (0..elements).any(|e| (pred >> (e * esize)) & 1 == 1);
            let val = if any_active {
                let raw = self.read_sve_mem_element(addr, mbytes)?;
                if signed {
                    (sext_elem(raw, (mbytes * 8) as u32) as u64) & elem_mask((esize * 8) as u32)
                } else {
                    raw
                }
            } else {
                0
            };
            let mut dst = [0u8; 16];
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 1 {
                    write_elem(&mut dst, e * esize, esize, val);
                }
            }
            self.v[zt] = u128::from_le_bytes(dst);
            return Ok(CpuExit::Continue);
        }

        // Contiguous LD1 (scalar + immediate): 1010010 dtype 0 imm4 101 Pg Rn Zt.
        if !is_store && insn >> 25 == 0b1010010 && b15_13 == 0b101 && (insn >> 20) & 1 == 0 {
            let dtype = (insn >> 21) & 0xF;
            let (esize, mbytes, signed) = sve_ld1_dtype(dtype);
            let elements = usize::from(self.sve_vl) / 8 / esize;
            // Scalar+immediate offset scales by the contiguous memory footprint,
            // not the architectural Z-register byte width. For example, LD1B
            // Zt.H has 8 halfword lanes but reads 8 bytes, so #1 addresses
            // base+8 at VL=128.
            let addr0 = base.wrapping_add((imm4 * (elements * mbytes) as i64) as u64);
            let mut dst = [0u8; 32];
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue; // inactive -> zero (LD1 is zeroing)
                }
                let ea = addr0.wrapping_add((e * mbytes) as u64);
                let raw = self.read_sve_mem_element(ea, mbytes)?;
                let val = if signed {
                    (sext_elem(raw, (mbytes * 8) as u32) as u64) & elem_mask((esize * 8) as u32)
                } else {
                    raw
                };
                write_elem(&mut dst, e * esize, esize, val);
            }
            self.v[zt] = u128::from_le_bytes(*dst.first_chunk().unwrap());
            self.z_upper[zt] = u128::from_le_bytes(*dst.last_chunk().unwrap());
            return Ok(CpuExit::Continue);
        }

        // Contiguous ST1 (scalar + immediate): 1110010 msz size 0 imm4 111 Pg Rn Zt.
        // msz=bits[24:23] memory width, size=bits[22:21] element width (>= msz).
        if is_store && insn >> 25 == 0b1110010 && b15_13 == 0b111 && (insn >> 20) & 1 == 0 {
            let msz = (insn >> 23) & 0x3;
            let size = (insn >> 21) & 0x3;
            if size < msz {
                return Ok(CpuExit::Undefined(insn)); // element must be >= memory size
            }
            let esize = 1usize << size;
            let mbytes = 1usize << msz;
            let elements = usize::from(self.sve_vl) / 8 / esize;
            // Scalar+immediate offset scales by the contiguous memory footprint,
            // not the architectural Z-register byte width.
            let addr0 = base.wrapping_add((imm4 * (elements * mbytes) as i64) as u64);
            let mut src = [0; 32];
            src[..16].copy_from_slice(&self.v[zt].to_le_bytes());
            src[16..].copy_from_slice(&self.z_upper[zt].to_le_bytes());
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue; // inactive -> leave memory unchanged
                }
                let ea = addr0.wrapping_add((e * mbytes) as u64);
                let val = read_elem(&src, e * esize, esize); // low msize bytes stored
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // LD1 (scalar + scalar register offset): 1010010 dtype Rm 010 Pg Rn Zt.
        // addr = base + (Xm + e) * mbytes. Rm==31 is UNDEFINED.
        if !is_store && insn >> 25 == 0b1010010 && b15_13 == 0b010 {
            let rm = ((insn >> 16) & 0x1F) as u8;
            if rm == 31 {
                return Ok(CpuExit::Undefined(insn));
            }
            let dtype = (insn >> 21) & 0xF;
            let (esize, mbytes, signed) = sve_ld1_dtype(dtype);
            let elements = 16 / esize;
            let addr0 = base.wrapping_add(self.get_x(rm).wrapping_mul(mbytes as u64));
            let mut dst = [0u8; 16];
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let ea = addr0.wrapping_add((e * mbytes) as u64);
                let raw = self.read_sve_mem_element(ea, mbytes)?;
                let val = if signed {
                    (sext_elem(raw, (mbytes * 8) as u32) as u64) & elem_mask((esize * 8) as u32)
                } else {
                    raw
                };
                write_elem(&mut dst, e * esize, esize, val);
            }
            self.v[zt] = u128::from_le_bytes(dst);
            return Ok(CpuExit::Continue);
        }

        // LDFF1 (first-fault contiguous, scalar+scalar): 1010010 dtype Rm 011 Pg
        // Rn Zt. Like LD1 (addr=base+(Xm+e)*mbytes) but the first active element
        // faults normally while later elements are suppressed (FFR cleared).
        if !is_store && insn >> 25 == 0b1010010 && b15_13 == 0b011 {
            let dtype = (insn >> 21) & 0xF;
            let (esize, mbytes, signed) = sve_ld1_dtype(dtype);
            let elements = 16 / esize;
            let rm = ((insn >> 16) & 0x1F) as u8;
            let addr0 = base.wrapping_add(self.get_x(rm).wrapping_mul(mbytes as u64));
            return self.exec_sve_ff_load(addr0, mbytes, esize, signed, elements, pred, zt, false);
        }

        // LDNF1 (non-fault contiguous, scalar+imm): 1010010 dtype 1 imm4 101 Pg
        // Rn Zt (bit20==1 separates it from LD1's bit20==0). No access faults;
        // any element that would fault is suppressed (FFR cleared).
        if !is_store && insn >> 25 == 0b1010010 && b15_13 == 0b101 && (insn >> 20) & 1 == 1 {
            let dtype = (insn >> 21) & 0xF;
            let (esize, mbytes, signed) = sve_ld1_dtype(dtype);
            let elements = 16 / esize;
            // Scalar+immediate offset scales by the contiguous memory footprint,
            // not the architectural Z-register byte width.
            let addr0 = base.wrapping_add((imm4 * (elements * mbytes) as i64) as u64);
            return self.exec_sve_ff_load(addr0, mbytes, esize, signed, elements, pred, zt, true);
        }

        // ST1 (scalar + scalar register offset): 1110010 msz size Rm 010 Pg Rn Zt.
        if is_store && insn >> 25 == 0b1110010 && b15_13 == 0b010 {
            let rm = ((insn >> 16) & 0x1F) as u8;
            if rm == 31 {
                return Ok(CpuExit::Undefined(insn));
            }
            let msz = (insn >> 23) & 0x3;
            let size = (insn >> 21) & 0x3;
            if size < msz {
                return Ok(CpuExit::Undefined(insn));
            }
            let esize = 1usize << size;
            let mbytes = 1usize << msz;
            let elements = 16 / esize;
            let addr0 = base.wrapping_add(self.get_x(rm).wrapping_mul(mbytes as u64));
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let ea = addr0.wrapping_add((e * mbytes) as u64);
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // LD1 gather (64-bit scalar base + vector offset, D elements):
        // 1100010 msz ig1 Zm 1 U ff Pg Rn Zt. esize=64; addr[e] = Xn +
        // (Zm[e] << scale); scale = msz when scaled (bits[22:21]==11) else 0;
        // load msize bytes and sign(U=0)/zero(U=1)-extend; inactive lanes zero.
        // bit22==1 (ig1 high) separates it from the vector-base form (ig1==01).
        // ff=bit13 selects the first-fault LDFF1 gather (faults on non-first active
        // lanes are suppressed and reflected in FFR; see exec_sve_gather_load).
        if insn >> 25 == 0b1100010 && (insn >> 22) & 1 == 1 && (insn >> 15) & 1 == 1 {
            let msz = (insn >> 23) & 0x3;
            let scaled = (insn >> 21) & 0x3 == 0b11;
            let unsigned = (insn >> 14) & 1 == 1;
            // No scaled-byte gather exists, and there is no signed 64-bit load
            // (LD1SD); both are unallocated and must trap, not read memory.
            if (scaled && msz == 0) || (!unsigned && msz == 3) {
                return Ok(CpuExit::Undefined(insn));
            }
            let zm = ((insn >> 16) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let scale = if scaled { msz } else { 0 };
            let esize = 8usize; // D
            let elements = 16 / esize;
            let offs = self.v[zm].to_le_bytes();
            let mut addrs = [0u64; 4];
            for (e, slot) in addrs.iter_mut().enumerate().take(elements) {
                let off = read_elem(&offs, e * esize, esize); // 64-bit unsigned offset
                *slot = base.wrapping_add(off << scale);
            }
            let first_fault = (insn >> 13) & 1 == 1;
            return self.exec_sve_gather_load(
                &addrs[..elements],
                mbytes,
                esize,
                !unsigned,
                pred,
                zt,
                first_fault,
            );
        }

        // LD1 gather (unpacked: D elements, 32-bit vector offset): 1100010 msz
        // xs scaled Zm 0 U ff Pg Rn Zt (bit15==0 vs the D.64 form's bit15==1).
        // esize=64; offset[e] = extend(Zm[e]<31:0>, xs) << scale. ff=bit13 selects the first-fault (LDFF1) variant; see exec_sve_gather_load.
        if insn >> 25 == 0b1100010 && (insn >> 15) & 1 == 0 {
            let msz = (insn >> 23) & 0x3;
            let xs_signed = (insn >> 22) & 1 == 1;
            let scaled = (insn >> 21) & 1 == 1;
            let unsigned = (insn >> 14) & 1 == 1;
            // No scaled-byte gather, and no signed 64-bit load (LD1SD); reject.
            if (scaled && msz == 0) || (!unsigned && msz == 3) {
                return Ok(CpuExit::Undefined(insn));
            }
            let zm = ((insn >> 16) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let scale = if scaled { msz } else { 0 };
            let esize = 8usize; // D
            let elements = 16 / esize;
            let offs = self.v[zm].to_le_bytes();
            let mut addrs = [0u64; 4];
            for (e, slot) in addrs.iter_mut().enumerate().take(elements) {
                let off32 = read_elem(&offs, e * esize, 4) as u32; // low 32 bits
                let off = if xs_signed {
                    off32 as i32 as i64 as u64
                } else {
                    off32 as u64
                };
                *slot = base.wrapping_add(off << scale);
            }
            let first_fault = (insn >> 13) & 1 == 1;
            return self.exec_sve_gather_load(
                &addrs[..elements],
                mbytes,
                esize,
                !unsigned,
                pred,
                zt,
                first_fault,
            );
        }

        // LD1 gather (32-bit scalar base + vector offset, S elements): 1000010
        // msz xs scaled Zm 0 U ff Pg Rn Zt. esize=32; offset[e] = extend(Zm[e]
        // <31:0>, xs) << scale (xs=1 SXTW signed, 0 UXTW unsigned). Checked after
        // LDR/STR/LD1R (which share the 1000010 prefix but have bits[24:23]==11
        // or bit15==1), so those win first for their encodings.
        if insn >> 25 == 0b1000010 && (insn >> 15) & 1 == 0 {
            let msz = (insn >> 23) & 0x3;
            if msz == 3 {
                return Ok(CpuExit::Undefined(insn)); // no doubleword in S-form
            }
            let xs_signed = (insn >> 22) & 1 == 1;
            let scaled = (insn >> 21) & 1 == 1;
            let unsigned = (insn >> 14) & 1 == 1;
            // No scaled-byte gather, and no signed word->S load (msz==2, U==0).
            if (scaled && msz == 0) || (!unsigned && msz == 2) {
                return Ok(CpuExit::Undefined(insn));
            }
            let zm = ((insn >> 16) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let scale = if scaled { msz } else { 0 };
            let esize = 4usize; // S
            let elements = 16 / esize;
            let offs = self.v[zm].to_le_bytes();
            let mut addrs = [0u64; 4];
            for (e, slot) in addrs.iter_mut().enumerate().take(elements) {
                let off32 = read_elem(&offs, e * esize, esize) as u32;
                let off = if xs_signed {
                    off32 as i32 as i64 as u64
                } else {
                    off32 as u64
                };
                *slot = base.wrapping_add(off << scale);
            }
            let first_fault = (insn >> 13) & 1 == 1;
            return self.exec_sve_gather_load(
                &addrs[..elements],
                mbytes,
                esize,
                !unsigned,
                pred,
                zt,
                first_fault,
            );
        }

        // ST1 scatter (64-bit scalar base + vector offset, D elements):
        // 1110010 msz ig1 Zm 101 Pg Rn Zt. addr[e] = Xn + (Zm[e] << scale);
        // scale = msz when scaled (bits[22:21]==01) else 0; store the low msize
        // bytes of each active D element (inactive lanes leave memory unchanged).
        // bit22==0 separates it from the vector-base scatter (ig1==10).
        if insn >> 25 == 0b1110010 && (insn >> 22) & 1 == 0 && (insn >> 13) & 0x7 == 0b101 {
            let msz = (insn >> 23) & 0x3;
            let scaled = (insn >> 21) & 0x3 == 0b01;
            if scaled && msz == 0 {
                return Ok(CpuExit::Undefined(insn)); // no scaled-byte scatter
            }
            let zm = ((insn >> 16) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let scale = if scaled { msz } else { 0 };
            let esize = 8usize; // D
            let elements = 16 / esize;
            let offs = self.v[zm].to_le_bytes();
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let off = read_elem(&offs, e * esize, esize);
                let ea = base.wrapping_add(off << scale);
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // ST1 scatter (32-bit scalar base + vector offset, S elements): 1110010
        // msz ig1 Zm 1 xs 0 Pg Rn Zt. esize=32; offset[e] = extend(Zm[e]<31:0>,
        // xs) << scale; scale = msz when scaled (bits[22:21]==11) else 0. bit13==0
        // separates this from the D-form scatter (bits[15:13]==101); bit22==1
        // (ig1 high) separates it from the unpacked x32 D-form scatter below.
        if insn >> 25 == 0b1110010
            && (insn >> 22) & 1 == 1
            && (insn >> 15) & 1 == 1
            && (insn >> 13) & 1 == 0
        {
            let msz = (insn >> 23) & 0x3;
            if msz == 3 {
                return Ok(CpuExit::Undefined(insn));
            }
            let scaled = (insn >> 21) & 0x3 == 0b11;
            if scaled && msz == 0 {
                return Ok(CpuExit::Undefined(insn)); // no scaled-byte scatter
            }
            let xs_signed = (insn >> 14) & 1 == 1;
            let zm = ((insn >> 16) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let scale = if scaled { msz } else { 0 };
            let esize = 4usize; // S
            let elements = 16 / esize;
            let offs = self.v[zm].to_le_bytes();
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let off32 = read_elem(&offs, e * esize, esize) as u32;
                let off = if xs_signed {
                    off32 as i32 as i64 as u64
                } else {
                    off32 as u64
                };
                let ea = base.wrapping_add(off << scale);
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // ST1 scatter (unpacked: D elements, 32-bit vector offset): 1110010 msz
        // ig1 Zm 1 xs 0 Pg Rn Zt with bit22==0 (ig1 high clear). esize=64;
        // offset[e] = extend(Zm[e]<31:0>, xs) << scale.
        if insn >> 25 == 0b1110010
            && (insn >> 22) & 1 == 0
            && (insn >> 15) & 1 == 1
            && (insn >> 13) & 1 == 0
        {
            let msz = (insn >> 23) & 0x3;
            let scaled = (insn >> 21) & 1 == 1;
            if scaled && msz == 0 {
                return Ok(CpuExit::Undefined(insn)); // no scaled-byte scatter
            }
            let xs_signed = (insn >> 14) & 1 == 1;
            let zm = ((insn >> 16) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let scale = if scaled { msz } else { 0 };
            let esize = 8usize; // D
            let elements = 16 / esize;
            let offs = self.v[zm].to_le_bytes();
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let off32 = read_elem(&offs, e * esize, 4) as u32;
                let off = if xs_signed {
                    off32 as i32 as i64 as u64
                } else {
                    off32 as u64
                };
                let ea = base.wrapping_add(off << scale);
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // LDNT1 gather (vector base + scalar offset): 1100010 msz 00 Rm 1 U 0
        // Pg Zn Zt for D elements, 1000010 msz 00 Rm 1 0 U Pg Zn Zt for S
        // elements. Each element's base is Zn[e], offset by Xm (or zero for
        // Rm==31). The non-temporal hint has no architectural effect. Signed
        // variants sign-extend from less than the size of the element.
        let gathers_words = insn >> 25 == 0b1000010 && (insn >> 14) & 0x3 == 0b10;
        let gathers_doublewords =
            insn >> 25 == 0b1100010 && (insn >> 15) & 1 == 1 && (insn >> 13) & 1 == 0;
        if (insn >> 21) & 0x3 == 0b00 && (gathers_words || gathers_doublewords) {
            let msz = (insn >> 23) & 0x3;
            let (esize, unsigned) = if gathers_words {
                (4usize, b15_13 & 0b001 != 0)
            } else {
                (8, b15_13 & 0b010 != 0)
            };
            let mbytes = 1usize << msz;
            if mbytes > esize || (!unsigned && mbytes == esize) {
                return Ok(CpuExit::Undefined(insn));
            }
            let elements = 16 / esize;
            let addrs = self.sve_vector_base_addresses(insn, esize);
            return self.exec_sve_gather_load(
                &addrs[..elements],
                mbytes,
                esize,
                !unsigned,
                pred,
                zt,
                false,
            );
        }

        // STNT1 scatter (vector base + scalar offset): 1110010 msz opc Rm 001
        // Pg Zn Zt, with opc==10 for S elements and opc==00 for D elements.
        if insn >> 25 == 0b1110010 && (insn >> 21) & 1 == 0 && b15_13 == 0b001 {
            let esize = if (insn >> 22) & 1 == 1 { 4usize } else { 8 };
            let mbytes = 1usize << ((insn >> 23) & 0x3);
            if mbytes > esize {
                return Ok(CpuExit::Undefined(insn));
            }
            let elements = 16 / esize;
            let addrs = self.sve_vector_base_addresses(insn, esize);
            let src = self.v[zt].to_le_bytes();
            for (e, &ea) in addrs[..elements].iter().enumerate() {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // LD1 gather (vector base + immediate, D elements): 1100010 msz 01 imm5
        // 1 U ff Pg Zn Zt. Each element's base IS Zn[e]; addr[e] = Zn[e] +
        // imm5 * mbytes. esize=64; load msize bytes, sign/zero-extend; zeroing.
        // ff=bit13 selects the first-fault (LDFF1) variant.
        if insn >> 25 == 0b1100010 && (insn >> 21) & 0x3 == 0b01 && (insn >> 15) & 1 == 1 {
            let msz = (insn >> 23) & 0x3;
            let unsigned = (insn >> 14) & 1 == 1;
            // No signed 64-bit load (LD1SD): msz==3 with U==0 is unallocated.
            if !unsigned && msz == 3 {
                return Ok(CpuExit::Undefined(insn));
            }
            let imm5 = (insn >> 16) & 0x1F;
            let zn_base = ((insn >> 5) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let esize = 8usize; // D
            let elements = 16 / esize;
            let bases = self.v[zn_base].to_le_bytes();
            let mut addrs = [0u64; 4];
            for (e, slot) in addrs.iter_mut().enumerate().take(elements) {
                let elem_base = read_elem(&bases, e * esize, esize);
                *slot = elem_base.wrapping_add((imm5 as u64) * (mbytes as u64));
            }
            let first_fault = (insn >> 13) & 1 == 1;
            return self.exec_sve_gather_load(
                &addrs[..elements],
                mbytes,
                esize,
                !unsigned,
                pred,
                zt,
                first_fault,
            );
        }

        // ST1 scatter (vector base + immediate, D elements): 1110010 msz 10 imm5
        // 101 Pg Zn Zt. addr[e] = Zn[e] + imm5 * mbytes; store low msize bytes.
        if insn >> 25 == 0b1110010 && (insn >> 21) & 0x3 == 0b10 && (insn >> 13) & 0x7 == 0b101 {
            let msz = (insn >> 23) & 0x3;
            let imm5 = (insn >> 16) & 0x1F;
            let zn_base = ((insn >> 5) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let esize = 8usize; // D
            let elements = 16 / esize;
            let bases = self.v[zn_base].to_le_bytes();
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let elem_base = read_elem(&bases, e * esize, esize);
                let ea = elem_base.wrapping_add((imm5 as u64) * (mbytes as u64));
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // LD1RQ (load and replicate quadword): 1010010 msz 00 ... with
        // bits[15:13]==001 (scalar+imm: addr=base+imm4*16) or ==000 (scalar+Xm:
        // addr=base+(Xm+e)*mbytes, Rm==31 UNDEFINED). At VL=128 the quadword is
        // the whole register, so this is a packed contiguous load (zeroing).
        if !is_store
            && insn >> 25 == 0b1010010
            && (insn >> 21) & 0x3 == 0b00
            && ((b15_13 == 0b001 && (insn >> 20) & 1 == 0) || b15_13 == 0b000)
        {
            let esize = 1usize << ((insn >> 23) & 0x3);
            let elements = 16 / esize;
            let addr0 = if b15_13 == 0b001 {
                base.wrapping_add((imm4 * 16) as u64)
            } else {
                let rm = ((insn >> 16) & 0x1F) as u8;
                if rm == 31 {
                    return Ok(CpuExit::Undefined(insn));
                }
                base.wrapping_add(self.get_x(rm).wrapping_mul(esize as u64))
            };
            let mut dst = [0u8; 16];
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let ea = addr0.wrapping_add((e * esize) as u64);
                let val = self.read_sve_mem_element(ea, esize)?;
                write_elem(&mut dst, e * esize, esize, val);
            }
            self.v[zt] = u128::from_le_bytes(dst);
            return Ok(CpuExit::Continue);
        }

        // LDNT1 (non-temporal contiguous load): 1010010 msz 000 imm4 111 Pg Rn
        // Zt. The non-temporal hint has no architectural effect, so this is a
        // packed LD1 (esize=msize, no extension, zeroing inactive).
        if !is_store && insn >> 25 == 0b1010010 && b15_13 == 0b111 && (insn >> 20) & 0x7 == 0b000 {
            let esize = 1usize << ((insn >> 23) & 0x3);
            let elements = 16 / esize;
            let addr0 = base.wrapping_add((imm4 * (elements * esize) as i64) as u64);
            let mut dst = [0u8; 16];
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let ea = addr0.wrapping_add((e * esize) as u64);
                let val = self.read_sve_mem_element(ea, esize)?;
                write_elem(&mut dst, e * esize, esize, val);
            }
            self.v[zt] = u128::from_le_bytes(dst);
            return Ok(CpuExit::Continue);
        }

        // STNT1 (non-temporal contiguous store): 1110010 msz 001 imm4 111 Pg Rn
        // Zt (bits[22:20]==001). A packed ST1.
        if is_store && insn >> 25 == 0b1110010 && b15_13 == 0b111 && (insn >> 20) & 0x7 == 0b001 {
            let esize = 1usize << ((insn >> 23) & 0x3);
            let elements = 16 / esize;
            let addr0 = base.wrapping_add((imm4 * (elements * esize) as i64) as u64);
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let ea = addr0.wrapping_add((e * esize) as u64);
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, esize, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // LDNT1 (non-temporal contiguous load, scalar+scalar register):
        // 1010010 msz 00 Rm 110 Pg Rn Zt. The non-temporal hint has no
        // architectural state effect.
        if !is_store && insn >> 25 == 0b1010010 && b15_13 == 0b110 && (insn >> 21) & 0x3 == 0 {
            let rm = ((insn >> 16) & 0x1F) as u8;
            if rm == 31 {
                return Ok(CpuExit::Undefined(insn));
            }
            let esize = 1usize << ((insn >> 23) & 0x3);
            let elements = 16 / esize;
            let addr0 = base.wrapping_add(self.get_x(rm).wrapping_mul(esize as u64));
            let mut dst = [0u8; 16];
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let ea = addr0.wrapping_add((e * esize) as u64);
                let val = self.read_sve_mem_element(ea, esize)?;
                write_elem(&mut dst, e * esize, esize, val);
            }
            self.v[zt] = u128::from_le_bytes(dst);
            return Ok(CpuExit::Continue);
        }

        // STNT1 (non-temporal contiguous store, scalar+scalar register):
        // 1110010 msz 00 Rm 011 Pg Rn Zt. A packed ST1 with a hint.
        if is_store && insn >> 25 == 0b1110010 && b15_13 == 0b011 && (insn >> 21) & 0x3 == 0 {
            let rm = ((insn >> 16) & 0x1F) as u8;
            if rm == 31 {
                return Ok(CpuExit::Undefined(insn));
            }
            let esize = 1usize << ((insn >> 23) & 0x3);
            let elements = 16 / esize;
            let addr0 = base.wrapping_add(self.get_x(rm).wrapping_mul(esize as u64));
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let ea = addr0.wrapping_add((e * esize) as u64);
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, esize, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // LD2/LD3/LD4 (contiguous, scalar+scalar register):
        // 1010010 msz opc Rm 110 Pg Rn Zt, opc in {01,10,11}.
        if !is_store && insn >> 25 == 0b1010010 && b15_13 == 0b110 && (insn >> 21) & 0x3 != 0 {
            let rm = ((insn >> 16) & 0x1F) as u8;
            if rm == 31 {
                return Ok(CpuExit::Undefined(insn));
            }
            let nreg = (((insn >> 21) & 0x3) + 1) as usize;
            let msz = (insn >> 23) & 0x3;
            let esize = 1usize << msz;
            let mbytes = esize;
            let elements = 16 / esize;
            let addr0 = base.wrapping_add(self.get_x(rm).wrapping_mul(esize as u64));
            let mut regs = [[0u8; 16]; 4];
            let mut a = addr0;
            for e in 0..elements {
                let active = (pred >> (e * esize)) & 1 == 1;
                for reg in regs.iter_mut().take(nreg) {
                    if active {
                        let val = self.read_sve_mem_element(a, mbytes)?;
                        write_elem(reg, e * esize, esize, val);
                    }
                    a = a.wrapping_add(mbytes as u64);
                }
            }
            for (r, reg) in regs.iter().enumerate().take(nreg) {
                self.v[(zt + r) % 32] = u128::from_le_bytes(*reg);
            }
            return Ok(CpuExit::Continue);
        }

        // ST2/ST3/ST4 (contiguous, scalar+scalar register):
        // 1110010 msz opc Rm 011 Pg Rn Zt, opc in {01,10,11}.
        if is_store && insn >> 25 == 0b1110010 && b15_13 == 0b011 && (insn >> 21) & 0x3 != 0 {
            let rm = ((insn >> 16) & 0x1F) as u8;
            if rm == 31 {
                return Ok(CpuExit::Undefined(insn));
            }
            let nreg = (((insn >> 21) & 0x3) + 1) as usize;
            let msz = (insn >> 23) & 0x3;
            let esize = 1usize << msz;
            let mbytes = esize;
            let elements = 16 / esize;
            let addr0 = base.wrapping_add(self.get_x(rm).wrapping_mul(esize as u64));
            let mut srcs = [[0u8; 16]; 4];
            for (r, src) in srcs.iter_mut().enumerate().take(nreg) {
                *src = self.v[(zt + r) % 32].to_le_bytes();
            }
            let mut a = addr0;
            for e in 0..elements {
                let active = (pred >> (e * esize)) & 1 == 1;
                for src in srcs.iter().take(nreg) {
                    if active {
                        let val = read_elem(src, e * esize, esize);
                        self.write_sve_mem_element(a, mbytes, val)?;
                    }
                    a = a.wrapping_add(mbytes as u64);
                }
            }
            return Ok(CpuExit::Continue);
        }

        // LD2/LD3/LD4 (contiguous, de-interleaving): 1010010 msz opc 0 imm4 111
        // Pg Rn Zt. opc=bits[22:21] in {01,10,11} -> nreg in {2,3,4}. Reads
        // nreg*elements consecutive structures and de-interleaves them so that
        // Z[(t+r)%32][e] = Mem[base + (e*nreg + r)*mbytes]; zeroes inactive lanes.
        if !is_store
            && insn >> 25 == 0b1010010
            && b15_13 == 0b111
            && (insn >> 20) & 1 == 0 // fixed 0; bit20==1 is unallocated
            && (insn >> 21) & 0x3 != 0b00
        {
            let nreg = (((insn >> 21) & 0x3) + 1) as usize;
            let msz = (insn >> 23) & 0x3;
            let esize = 1usize << msz;
            let elements = 16 / esize;
            let mbytes = esize;
            let addr0 = base.wrapping_add((imm4 * (elements * nreg * mbytes) as i64) as u64);
            let mut regs = [[0u8; 16]; 4];
            let mut a = addr0;
            for e in 0..elements {
                let active = (pred >> (e * esize)) & 1 == 1;
                for reg in regs.iter_mut().take(nreg) {
                    if active {
                        let val = self.read_sve_mem_element(a, mbytes)?;
                        write_elem(reg, e * esize, esize, val);
                    }
                    a = a.wrapping_add(mbytes as u64);
                }
            }
            for r in 0..nreg {
                self.v[(zt + r) % 32] = u128::from_le_bytes(regs[r]);
            }
            return Ok(CpuExit::Continue);
        }

        // ST2/ST3/ST4 (contiguous, interleaving): 1110010 msz opc 1 imm4 111 Pg
        // Rn Zt. bit20==1 separates it from ST1 (bit20==0). Interleaves the nreg
        // source registers: Mem[base + (e*nreg + r)*mbytes] = Z[(t+r)%32][e].
        if is_store
            && insn >> 25 == 0b1110010
            && b15_13 == 0b111
            && (insn >> 20) & 1 == 1
            && (insn >> 21) & 0x3 != 0b00
        {
            let nreg = (((insn >> 21) & 0x3) + 1) as usize;
            let msz = (insn >> 23) & 0x3;
            let esize = 1usize << msz;
            let elements = 16 / esize;
            let mbytes = esize;
            let addr0 = base.wrapping_add((imm4 * (elements * nreg * mbytes) as i64) as u64);
            let mut srcs = [[0u8; 16]; 4];
            for r in 0..nreg {
                srcs[r] = self.v[(zt + r) % 32].to_le_bytes();
            }
            let mut a = addr0;
            for e in 0..elements {
                let active = (pred >> (e * esize)) & 1 == 1;
                for src in srcs.iter().take(nreg) {
                    if active {
                        let val = read_elem(src, e * esize, esize);
                        self.write_sve_mem_element(a, mbytes, val)?;
                    }
                    a = a.wrapping_add(mbytes as u64);
                }
            }
            return Ok(CpuExit::Continue);
        }

        // LD1 gather (S-form vector base + immediate): 1000010 msz 01 imm5 1 U
        // ff Pg Zn Zt. esize=32; the per-element base is the 32-bit Zn[e]
        // (zero-extended); addr[e] = Zn[e] + imm5*mbytes. bit22==0 (bits[22:21]
        // ==01) separates it from LD1R (bit22==1). ff=bit13 selects the first-fault (LDFF1) variant.
        if insn >> 25 == 0b1000010 && (insn >> 21) & 0x3 == 0b01 && (insn >> 15) & 1 == 1 {
            let msz = (insn >> 23) & 0x3;
            if msz == 3 {
                return Ok(CpuExit::Undefined(insn)); // no doubleword in S-form
            }
            let unsigned = (insn >> 14) & 1 == 1;
            // No signed word->S load: msz==2 with U==0 is unallocated.
            if !unsigned && msz == 2 {
                return Ok(CpuExit::Undefined(insn));
            }
            let imm5 = (insn >> 16) & 0x1F;
            let zn_base = ((insn >> 5) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let esize = 4usize; // S
            let elements = 16 / esize;
            let bases = self.v[zn_base].to_le_bytes();
            let mut addrs = [0u64; 4];
            for (e, slot) in addrs.iter_mut().enumerate().take(elements) {
                let elem_base = read_elem(&bases, e * esize, esize); // 32-bit base
                *slot = elem_base.wrapping_add((imm5 as u64) * (mbytes as u64));
            }
            let first_fault = (insn >> 13) & 1 == 1;
            return self.exec_sve_gather_load(
                &addrs[..elements],
                mbytes,
                esize,
                !unsigned,
                pred,
                zt,
                first_fault,
            );
        }

        // ST1 scatter (S-form vector base + immediate): 1110010 msz 11 imm5 101
        // Pg Zn Zt. esize=32; addr[e] = Zn[e]<31:0> + imm5*mbytes. bits[22:21]
        // ==11 separates it from the D.64 (00/01) and D vector-base (10) forms.
        if insn >> 25 == 0b1110010 && (insn >> 21) & 0x3 == 0b11 && (insn >> 13) & 0x7 == 0b101 {
            let msz = (insn >> 23) & 0x3;
            if msz == 3 {
                return Ok(CpuExit::Undefined(insn));
            }
            let imm5 = (insn >> 16) & 0x1F;
            let zn_base = ((insn >> 5) & 0x1F) as usize;
            let mbytes = 1usize << msz;
            let esize = 4usize; // S
            let elements = 16 / esize;
            let bases = self.v[zn_base].to_le_bytes();
            let src = self.v[zt].to_le_bytes();
            for e in 0..elements {
                if (pred >> (e * esize)) & 1 == 0 {
                    continue;
                }
                let elem_base = read_elem(&bases, e * esize, esize);
                let ea = elem_base.wrapping_add((imm5 as u64) * (mbytes as u64));
                let val = read_elem(&src, e * esize, esize);
                self.write_sve_mem_element(ea, mbytes, val)?;
            }
            return Ok(CpuExit::Continue);
        }

        // Other SVE memory forms (gather/vector first-fault) are not yet modelled.
        Ok(CpuExit::Undefined(insn))
    }

    /// Load the element of `mbytes` bytes at `ea`, zero-extended. Its bytes can be
    /// in two pages.
    pub(crate) fn read_sve_mem_element(&self, ea: u64, mbytes: usize) -> Result<u64, ArmError> {
        match mbytes {
            1 => self.mem_read_u8(ea).map(u64::from),
            2 => self.mem_read_u16(ea).map(u64::from),
            4 => self.mem_read_u32(ea).map(u64::from),
            _ => self.mem_read_u64(ea),
        }
    }

    /// Store the low `mbytes` bytes of `value` at `ea`.
    fn write_sve_mem_element(
        &mut self,
        ea: u64,
        mbytes: usize,
        value: u64,
    ) -> Result<(), ArmError> {
        match mbytes {
            1 => self.mem_write_u8(ea, value as u8),
            2 => self.mem_write_u16(ea, value as u16),
            4 => self.mem_write_u32(ea, value as u32),
            _ => self.mem_write_u64(ea, value),
        }
    }

    pub(crate) fn clear_sve_ffr_from_element(&mut self, e: usize, esize: usize) {
        let bit = e * esize;
        let keep = if bit == 0 { 0 } else { (1u32 << bit) - 1 };
        self.sve_ffr &= keep;
    }

    /// Shared body for the contiguous first-fault (LDFF1) and non-fault (LDNF1)
    /// loads. Loads each active element; on an access that cannot be performed
    /// the access is suppressed: for LDFF1 the very first active element still
    /// faults normally, but any later element (and every element for LDNF1) is
    /// suppressed, the FFR is cleared from that element onward, and the
    /// suppressed/inactive lanes are zeroed. With no fault this is exactly LD1.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_sve_ff_load(
        &mut self,
        addr0: u64,
        mbytes: usize,
        esize: usize,
        signed: bool,
        elements: usize,
        pred: u32,
        zt: usize,
        nonfault: bool,
    ) -> Result<CpuExit, ArmError> {
        let mut dst = [0u8; 16];
        let mut first = true;
        let mut faulted = false;
        for e in 0..elements {
            if (pred >> (e * esize)) & 1 != 1 {
                continue; // inactive -> zero
            }
            if faulted {
                continue;
            }
            let ea = addr0.wrapping_add((e * mbytes) as u64);
            let read = self.read_sve_mem_element(ea, mbytes);
            match read {
                Ok(raw) => {
                    let val = if signed {
                        (sext_elem(raw, (mbytes * 8) as u32) as u64) & elem_mask((esize * 8) as u32)
                    } else {
                        raw
                    };
                    write_elem(&mut dst, e * esize, esize, val);
                    first = false;
                }
                Err(err) => {
                    if first && !nonfault {
                        return Err(err); // LDFF1's first active element faults normally
                    }
                    self.clear_sve_ffr_from_element(e, esize);
                    faulted = true;
                }
            }
        }
        self.v[zt] = u128::from_le_bytes(dst);
        Ok(CpuExit::Continue)
    }

    /// The address of each element of a non-temporal gather or scatter: the
    /// unsigned element of Zn, whose size is `esize` bytes, plus Xm or zero.
    fn sve_vector_base_addresses(&self, insn: u32, esize: usize) -> [u64; 4] {
        let rm = ((insn >> 16) & 0x1F) as u8;
        let offset = if rm == 31 { 0 } else { self.get_x(rm) };
        let bases = self.v[((insn >> 5) & 0x1F) as usize].to_le_bytes();
        let mut addrs = [0u64; 4];
        for (e, slot) in addrs.iter_mut().enumerate().take(16 / esize) {
            *slot = read_elem(&bases, e * esize, esize).wrapping_add(offset);
        }
        addrs
    }

    /// Shared gather-load body with first-fault (LDFF1) modelling. `addrs[e]` is
    /// the precomputed effective address for lane `e`. For a plain LD1 gather
    /// (`first_fault == false`) every active lane faults normally; for an LDFF1
    /// gather (`first_fault == true`) the first active lane faults normally while
    /// any later faulting lane is suppressed (its result left zero), FFR is
    /// cleared from that element onward, and later lanes are still attempted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_sve_gather_load(
        &mut self,
        addrs: &[u64],
        mbytes: usize,
        esize: usize,
        signed: bool,
        pred: u32,
        zt: usize,
        first_fault: bool,
    ) -> Result<CpuExit, ArmError> {
        let mut dst = [0u8; 16];
        let mut first = true;
        for (e, &ea) in addrs.iter().enumerate() {
            if (pred >> (e * esize)) & 1 != 1 {
                continue; // inactive -> zero
            }
            let read = self.read_sve_mem_element(ea, mbytes);
            match read {
                Ok(raw) => {
                    let val = if signed {
                        (sext_elem(raw, (mbytes * 8) as u32) as u64) & elem_mask((esize * 8) as u32)
                    } else {
                        raw
                    };
                    write_elem(&mut dst, e * esize, esize, val);
                    first = false;
                }
                Err(err) => {
                    // Plain LD1 gather: any active-lane fault propagates. LDFF1
                    // gather: the first active lane faults normally; later faults
                    // are suppressed and reflected in FFR.
                    if !first_fault || first {
                        return Err(err);
                    }
                    self.clear_sve_ffr_from_element(e, esize);
                }
            }
        }
        self.v[zt] = u128::from_le_bytes(dst);
        Ok(CpuExit::Continue)
    }
}
