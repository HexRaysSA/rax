//! Hardware JVM bytecode execution engine (`CPSR.J = 1`) for ARM926EJ-S Jazelle DBX.

use std::cmp::Ordering;

use super::stack_cache::{JazelleAccessError, StackCacheTx, jazelle_read_word};
use super::{JazelleStepResult, VEC_CONFIG_INVALID};
use crate::isa::arm::aarch32::cpu::ArmMemory;
use crate::isa::arm::aarch32::instructions::Executor;

#[inline]
fn fetch_u8<M: ArmMemory>(mem: &M, addr: u32) -> Result<u8, JazelleAccessError> {
    mem.fetch_byte(addr)
        .map_err(|err| JazelleAccessError::Prefetch { addr, err })
}

#[inline]
fn fetch_be_u16<M: ArmMemory>(mem: &M, addr: u32) -> Result<u16, JazelleAccessError> {
    let b0 = fetch_u8(mem, addr)?;
    let b1 = fetch_u8(mem, addr.wrapping_add(1))?;
    Ok(u16::from_be_bytes([b0, b1]))
}

#[inline]
fn fetch_be_i16<M: ArmMemory>(mem: &M, addr: u32) -> Result<i16, JazelleAccessError> {
    fetch_be_u16(mem, addr).map(|v| v as i16)
}

#[inline]
fn fetch_be_i32<M: ArmMemory>(mem: &M, addr: u32) -> Result<i32, JazelleAccessError> {
    let b0 = fetch_u8(mem, addr)?;
    let b1 = fetch_u8(mem, addr.wrapping_add(1))?;
    let b2 = fetch_u8(mem, addr.wrapping_add(2))?;
    let b3 = fetch_u8(mem, addr.wrapping_add(3))?;
    Ok(i32::from_be_bytes([b0, b1, b2, b3]))
}

#[inline]
fn map_fault(
    cpu: &mut crate::isa::arm::aarch32::cpu::Armv7Cpu,
    err: JazelleAccessError,
) -> JazelleStepResult {
    match err {
        JazelleAccessError::Prefetch { addr, err } => {
            JazelleStepResult::PrefetchFault { addr, err }
        }
        JazelleAccessError::Data { addr, write, err } => {
            if matches!(
                err,
                crate::isa::arm::aarch32::cpu::MemoryError::Unaligned(_)
            ) && cpu.core_profile().is_pre_v6()
            {
                cpu.cp15.dfsr = 0x01;
                cpu.cp15.dfar = addr;
            }
            JazelleStepResult::DataFault { addr, write, err }
        }
    }
}

impl<'a, M: ArmMemory> Executor<'a, M> {
    /// Invoke a negative-offset Jazelle exception handler (`[R5 + neg_offset]`, e.g.
    /// `-4` Config Invalid, `-8` NullPointerException, `-12` ArrayIndexOutOfBoundsException),
    /// flushing any active `R0..R3` stack cache when `flush_cache` is true.
    pub fn trap_jazelle_negative_vector(
        &mut self,
        jpc: u32,
        neg_offset: i32,
        flush_cache: bool,
    ) -> JazelleStepResult {
        let vec_addr = self.cpu.regs[5].wrapping_add(neg_offset as u32);
        if flush_cache {
            if let Some(mut tx) = StackCacheTx::from_cpu(self.cpu) {
                return match tx.commit_trap_to_arm(self.cpu, self.mem, jpc, vec_addr) {
                    Ok(target) => JazelleStepResult::TrapToArm(target),
                    Err(e) => map_fault(self.cpu, e),
                };
            }
        }
        match jazelle_read_word(self.cpu, self.mem, vec_addr) {
            Ok(handler) => {
                if neg_offset == VEC_CONFIG_INVALID {
                    self.cpu.jazelle.joscr |= super::JOSCR_CV;
                }
                self.cpu.regs[14] = jpc;
                self.cpu.cpsr.j = false;
                self.cpu.cpsr.t = false;
                let target = handler & !3;
                self.cpu.regs[15] = target;
                JazelleStepResult::TrapToArm(target)
            }
            Err(e) => map_fault(self.cpu, e),
        }
    }

    /// Execute one JVM bytecode at `PC` (`R15`) in hardware Jazelle DBX (`CPSR.J = 1`) state.
    pub fn step_jazelle(&mut self) -> JazelleStepResult {
        let jpc = self.cpu.regs[15];

        // If JMCR.JE or JOSCR.CV was cleared asynchronously, or R4[4:2] > 4,
        // trap immediately to [R5 - 4] Configuration Invalid without corrupting R4/R6.
        if !self.cpu.jazelle.enabled() || !self.cpu.jazelle.config_valid() {
            return self.trap_jazelle_negative_vector(jpc, VEC_CONFIG_INVALID, false);
        }
        let Some(mut tx) = StackCacheTx::from_cpu(self.cpu) else {
            return self.trap_jazelle_negative_vector(jpc, VEC_CONFIG_INVALID, false);
        };

        let opcode = match fetch_u8(self.mem, jpc) {
            Ok(b) => b,
            Err(e) => return map_fault(self.cpu, e),
        };

        match self.eval_jazelle_opcode(jpc, opcode, &mut tx) {
            Ok(Some(next_jpc)) => match tx.commit_hardware(self.cpu, self.mem, next_jpc) {
                Ok(()) => JazelleStepResult::Continue(next_jpc),
                Err(e) => map_fault(self.cpu, e),
            },
            Ok(None) => {
                // Opcode is handled by ARM software at [R5 + opcode * 4].
                // Rebuild a fresh transaction from untouched CPU state so any partial
                // stack pops prior to fallback (e.g. malformed tableswitch/wide) are discarded!
                let Some(mut trap_tx) = StackCacheTx::from_cpu(self.cpu) else {
                    return self.trap_jazelle_negative_vector(jpc, VEC_CONFIG_INVALID, false);
                };
                let vec_addr = self.cpu.regs[5].wrapping_add(u32::from(opcode) * 4);
                match trap_tx.commit_trap_to_arm(self.cpu, self.mem, jpc, vec_addr) {
                    Ok(target) => JazelleStepResult::TrapToArm(target),
                    Err(e) => map_fault(self.cpu, e),
                }
            }
            Err(e) => map_fault(self.cpu, e),
        }
    }

    /// Evaluate a single JVM bytecode on `tx`.
    /// Returns:
    /// - `Ok(Some(next_jpc))` when executed directly in hardware;
    /// - `Ok(None)` when the opcode must flush-and-trap to `[R5 + opcode * 4]`;
    /// - `Err(fault)` on precise Prefetch or Data Abort.
    fn eval_jazelle_opcode(
        &self,
        jpc: u32,
        opcode: u8,
        tx: &mut StackCacheTx,
    ) -> Result<Option<u32>, JazelleAccessError> {
        let cpu = &*self.cpu;
        let mem = &*self.mem;

        let next_jpc = match opcode {
            // nop
            0x00 => jpc.wrapping_add(1),

            // aconst_null
            0x01 => {
                tx.push_u32(0);
                jpc.wrapping_add(1)
            }

            // iconst_m1 .. iconst_5
            0x02..=0x08 => {
                let val = (i32::from(opcode) - 3) as u32;
                tx.push_u32(val);
                jpc.wrapping_add(1)
            }

            // lconst_0, lconst_1
            0x09..=0x0A => {
                tx.push_u64(u64::from(opcode - 0x09));
                jpc.wrapping_add(1)
            }

            // fconst_0, fconst_1, fconst_2
            0x0B => {
                tx.push_u32(0.0f32.to_bits());
                jpc.wrapping_add(1)
            }
            0x0C => {
                tx.push_u32(1.0f32.to_bits());
                jpc.wrapping_add(1)
            }
            0x0D => {
                tx.push_u32(2.0f32.to_bits());
                jpc.wrapping_add(1)
            }

            // dconst_0, dconst_1
            0x0E => {
                tx.push_u64(0.0f64.to_bits());
                jpc.wrapping_add(1)
            }
            0x0F => {
                tx.push_u64(1.0f64.to_bits());
                jpc.wrapping_add(1)
            }

            // bipush
            0x10 => {
                let imm = fetch_u8(mem, jpc.wrapping_add(1))? as i8 as i32 as u32;
                tx.push_u32(imm);
                jpc.wrapping_add(2)
            }

            // sipush
            0x11 => {
                let imm = fetch_be_i16(mem, jpc.wrapping_add(1))? as i32 as u32;
                tx.push_u32(imm);
                jpc.wrapping_add(3)
            }

            // iload, fload, aload
            0x15 | 0x17 | 0x19 => {
                let idx = u32::from(fetch_u8(mem, jpc.wrapping_add(1))?);
                let val = tx.read_local_u32(cpu, mem, idx)?;
                tx.push_u32(val);
                jpc.wrapping_add(2)
            }

            // lload, dload
            0x16 | 0x18 => {
                let idx = u32::from(fetch_u8(mem, jpc.wrapping_add(1))?);
                let lo = tx.read_local_u32(cpu, mem, idx)?;
                let hi = tx.read_local_u32(cpu, mem, idx.wrapping_add(1))?;
                tx.push_u32(lo);
                tx.push_u32(hi);
                jpc.wrapping_add(2)
            }

            // iload_0..3, fload_0..3, aload_0..3
            0x1A..=0x1D | 0x22..=0x25 | 0x2A..=0x2D => {
                let idx = u32::from((opcode - 0x1A) & 3);
                let val = tx.read_local_u32(cpu, mem, idx)?;
                tx.push_u32(val);
                jpc.wrapping_add(1)
            }

            // lload_0..3, dload_0..3
            0x1E..=0x21 | 0x26..=0x29 => {
                let idx = u32::from((opcode - 0x1E) & 3);
                let lo = tx.read_local_u32(cpu, mem, idx)?;
                let hi = tx.read_local_u32(cpu, mem, idx.wrapping_add(1))?;
                tx.push_u32(lo);
                tx.push_u32(hi);
                jpc.wrapping_add(1)
            }

            // istore, fstore, astore
            0x36 | 0x38 | 0x3A => {
                let idx = u32::from(fetch_u8(mem, jpc.wrapping_add(1))?);
                let val = tx.pop_u32(cpu, mem)?;
                tx.write_local_u32(idx, val);
                jpc.wrapping_add(2)
            }

            // lstore, dstore
            0x37 | 0x39 => {
                let idx = u32::from(fetch_u8(mem, jpc.wrapping_add(1))?);
                let hi = tx.pop_u32(cpu, mem)?;
                let lo = tx.pop_u32(cpu, mem)?;
                tx.write_local_u32(idx, lo);
                tx.write_local_u32(idx.wrapping_add(1), hi);
                jpc.wrapping_add(2)
            }

            // istore_0..3, fstore_0..3, astore_0..3
            0x3B..=0x3E | 0x43..=0x46 | 0x4B..=0x4E => {
                let idx = u32::from((opcode - 0x3B) & 3);
                let val = tx.pop_u32(cpu, mem)?;
                tx.write_local_u32(idx, val);
                jpc.wrapping_add(1)
            }

            // lstore_0..3, dstore_0..3
            0x3F..=0x42 | 0x47..=0x4A => {
                let idx = u32::from((opcode - 0x3F) & 3);
                let hi = tx.pop_u32(cpu, mem)?;
                let lo = tx.pop_u32(cpu, mem)?;
                tx.write_local_u32(idx, lo);
                tx.write_local_u32(idx.wrapping_add(1), hi);
                jpc.wrapping_add(1)
            }

            // pop
            0x57 => {
                let _ = tx.pop_u32(cpu, mem)?;
                jpc.wrapping_add(1)
            }

            // pop2
            0x58 => {
                let _ = tx.pop_u32(cpu, mem)?;
                let _ = tx.pop_u32(cpu, mem)?;
                jpc.wrapping_add(1)
            }

            // dup
            0x59 => {
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1);
                tx.push_u32(v1);
                jpc.wrapping_add(1)
            }

            // dup_x1
            0x5A => {
                let v1 = tx.pop_u32(cpu, mem)?;
                let v2 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1);
                tx.push_u32(v2);
                tx.push_u32(v1);
                jpc.wrapping_add(1)
            }

            // dup_x2
            0x5B => {
                let v1 = tx.pop_u32(cpu, mem)?;
                let v2 = tx.pop_u32(cpu, mem)?;
                let v3 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1);
                tx.push_u32(v3);
                tx.push_u32(v2);
                tx.push_u32(v1);
                jpc.wrapping_add(1)
            }

            // dup2
            0x5C => {
                let v1 = tx.pop_u32(cpu, mem)?;
                let v2 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v2);
                tx.push_u32(v1);
                tx.push_u32(v2);
                tx.push_u32(v1);
                jpc.wrapping_add(1)
            }

            // dup2_x1
            0x5D => {
                let v1 = tx.pop_u32(cpu, mem)?;
                let v2 = tx.pop_u32(cpu, mem)?;
                let v3 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v2);
                tx.push_u32(v1);
                tx.push_u32(v3);
                tx.push_u32(v2);
                tx.push_u32(v1);
                jpc.wrapping_add(1)
            }

            // dup2_x2
            0x5E => {
                let v1 = tx.pop_u32(cpu, mem)?;
                let v2 = tx.pop_u32(cpu, mem)?;
                let v3 = tx.pop_u32(cpu, mem)?;
                let v4 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v2);
                tx.push_u32(v1);
                tx.push_u32(v4);
                tx.push_u32(v3);
                tx.push_u32(v2);
                tx.push_u32(v1);
                jpc.wrapping_add(1)
            }

            // swap
            0x5F => {
                let v1 = tx.pop_u32(cpu, mem)?;
                let v2 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1);
                tx.push_u32(v2);
                jpc.wrapping_add(1)
            }

            // iadd
            0x60 => {
                let v2 = tx.pop_u32(cpu, mem)?;
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1.wrapping_add(v2));
                jpc.wrapping_add(1)
            }

            // ladd
            0x61 => {
                let v2 = tx.pop_u64(cpu, mem)?;
                let v1 = tx.pop_u64(cpu, mem)?;
                tx.push_u64(v1.wrapping_add(v2));
                jpc.wrapping_add(1)
            }

            // isub
            0x64 => {
                let v2 = tx.pop_u32(cpu, mem)?;
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1.wrapping_sub(v2));
                jpc.wrapping_add(1)
            }

            // lsub
            0x65 => {
                let v2 = tx.pop_u64(cpu, mem)?;
                let v1 = tx.pop_u64(cpu, mem)?;
                tx.push_u64(v1.wrapping_sub(v2));
                jpc.wrapping_add(1)
            }

            // imul
            0x68 => {
                let v2 = tx.pop_u32(cpu, mem)? as i32;
                let v1 = tx.pop_u32(cpu, mem)? as i32;
                tx.push_u32(v1.wrapping_mul(v2) as u32);
                jpc.wrapping_add(1)
            }

            // ineg
            0x74 => {
                let v = tx.pop_u32(cpu, mem)? as i32;
                tx.push_u32(v.wrapping_neg() as u32);
                jpc.wrapping_add(1)
            }

            // lneg
            0x75 => {
                let v = tx.pop_u64(cpu, mem)? as i64;
                tx.push_u64(v.wrapping_neg() as u64);
                jpc.wrapping_add(1)
            }

            // ishl
            0x78 => {
                let s = tx.pop_u32(cpu, mem)? & 0x1F;
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1 << s);
                jpc.wrapping_add(1)
            }

            // lshl (shift count is a 32-bit int masked by 0x3F!)
            0x79 => {
                let s = tx.pop_u32(cpu, mem)? & 0x3F;
                let v1 = tx.pop_u64(cpu, mem)?;
                tx.push_u64(v1 << s);
                jpc.wrapping_add(1)
            }

            // ishr
            0x7A => {
                let s = tx.pop_u32(cpu, mem)? & 0x1F;
                let v1 = tx.pop_u32(cpu, mem)? as i32;
                tx.push_u32((v1 >> s) as u32);
                jpc.wrapping_add(1)
            }

            // lshr
            0x7B => {
                let s = tx.pop_u32(cpu, mem)? & 0x3F;
                let v1 = tx.pop_u64(cpu, mem)? as i64;
                tx.push_u64((v1 >> s) as u64);
                jpc.wrapping_add(1)
            }

            // iushr
            0x7C => {
                let s = tx.pop_u32(cpu, mem)? & 0x1F;
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1 >> s);
                jpc.wrapping_add(1)
            }

            // lushr
            0x7D => {
                let s = tx.pop_u32(cpu, mem)? & 0x3F;
                let v1 = tx.pop_u64(cpu, mem)?;
                tx.push_u64(v1 >> s);
                jpc.wrapping_add(1)
            }

            // iand
            0x7E => {
                let v2 = tx.pop_u32(cpu, mem)?;
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1 & v2);
                jpc.wrapping_add(1)
            }

            // land
            0x7F => {
                let v2 = tx.pop_u64(cpu, mem)?;
                let v1 = tx.pop_u64(cpu, mem)?;
                tx.push_u64(v1 & v2);
                jpc.wrapping_add(1)
            }

            // ior
            0x80 => {
                let v2 = tx.pop_u32(cpu, mem)?;
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1 | v2);
                jpc.wrapping_add(1)
            }

            // lor
            0x81 => {
                let v2 = tx.pop_u64(cpu, mem)?;
                let v1 = tx.pop_u64(cpu, mem)?;
                tx.push_u64(v1 | v2);
                jpc.wrapping_add(1)
            }

            // ixor
            0x82 => {
                let v2 = tx.pop_u32(cpu, mem)?;
                let v1 = tx.pop_u32(cpu, mem)?;
                tx.push_u32(v1 ^ v2);
                jpc.wrapping_add(1)
            }

            // lxor
            0x83 => {
                let v2 = tx.pop_u64(cpu, mem)?;
                let v1 = tx.pop_u64(cpu, mem)?;
                tx.push_u64(v1 ^ v2);
                jpc.wrapping_add(1)
            }

            // iinc
            0x84 => {
                let idx = u32::from(fetch_u8(mem, jpc.wrapping_add(1))?);
                let delta = fetch_u8(mem, jpc.wrapping_add(2))? as i8 as i32 as u32;
                let cur = tx.read_local_u32(cpu, mem, idx)?;
                tx.write_local_u32(idx, cur.wrapping_add(delta));
                jpc.wrapping_add(3)
            }

            // i2l
            0x85 => {
                let v = tx.pop_u32(cpu, mem)? as i32 as i64 as u64;
                tx.push_u64(v);
                jpc.wrapping_add(1)
            }

            // l2i
            0x88 => {
                let v = tx.pop_u64(cpu, mem)? as u32;
                tx.push_u32(v);
                jpc.wrapping_add(1)
            }

            // i2b
            0x91 => {
                let v = (tx.pop_u32(cpu, mem)? as i8) as i32 as u32;
                tx.push_u32(v);
                jpc.wrapping_add(1)
            }

            // i2c
            0x92 => {
                let v = u32::from(tx.pop_u32(cpu, mem)? as u16);
                tx.push_u32(v);
                jpc.wrapping_add(1)
            }

            // i2s
            0x93 => {
                let v = (tx.pop_u32(cpu, mem)? as i16) as i32 as u32;
                tx.push_u32(v);
                jpc.wrapping_add(1)
            }

            // lcmp
            0x94 => {
                let v2 = tx.pop_u64(cpu, mem)? as i64;
                let v1 = tx.pop_u64(cpu, mem)? as i64;
                let res: i32 = match v1.cmp(&v2) {
                    Ordering::Greater => 1,
                    Ordering::Equal => 0,
                    Ordering::Less => -1,
                };
                tx.push_u32(res as u32);
                jpc.wrapping_add(1)
            }

            // ifeq, ifne, iflt, ifge, ifgt, ifle
            0x99..=0x9E => {
                let off = i32::from(fetch_be_i16(mem, jpc.wrapping_add(1))?);
                let v = tx.pop_u32(cpu, mem)? as i32;
                let taken = match opcode {
                    0x99 => v == 0,
                    0x9A => v != 0,
                    0x9B => v < 0,
                    0x9C => v >= 0,
                    0x9D => v > 0,
                    _ => v <= 0,
                };
                if taken {
                    jpc.wrapping_add(off as u32)
                } else {
                    jpc.wrapping_add(3)
                }
            }

            // if_icmpeq .. if_icmple
            0x9F..=0xA4 => {
                let off = i32::from(fetch_be_i16(mem, jpc.wrapping_add(1))?);
                let v2 = tx.pop_u32(cpu, mem)? as i32;
                let v1 = tx.pop_u32(cpu, mem)? as i32;
                let taken = match opcode {
                    0x9F => v1 == v2,
                    0xA0 => v1 != v2,
                    0xA1 => v1 < v2,
                    0xA2 => v1 >= v2,
                    0xA3 => v1 > v2,
                    _ => v1 <= v2,
                };
                if taken {
                    jpc.wrapping_add(off as u32)
                } else {
                    jpc.wrapping_add(3)
                }
            }

            // if_acmpeq, if_acmpne
            0xA5..=0xA6 => {
                let off = i32::from(fetch_be_i16(mem, jpc.wrapping_add(1))?);
                let v2 = tx.pop_u32(cpu, mem)?;
                let v1 = tx.pop_u32(cpu, mem)?;
                let taken = if opcode == 0xA5 { v1 == v2 } else { v1 != v2 };
                if taken {
                    jpc.wrapping_add(off as u32)
                } else {
                    jpc.wrapping_add(3)
                }
            }

            // goto
            0xA7 => {
                let off = i32::from(fetch_be_i16(mem, jpc.wrapping_add(1))?);
                jpc.wrapping_add(off as u32)
            }

            // tableswitch
            0xAA => {
                let base = (jpc & !3).wrapping_add(4);
                let default_off = fetch_be_i32(mem, base)?;
                let low = fetch_be_i32(mem, base.wrapping_add(4))?;
                let high = fetch_be_i32(mem, base.wrapping_add(8))?;
                if low > high {
                    return Ok(None);
                }
                let index = tx.pop_u32(cpu, mem)? as i32;
                if index < low || index > high {
                    jpc.wrapping_add(default_off as u32)
                } else {
                    let slot = (i64::from(index) - i64::from(low)) as u32;
                    let entry_addr = base.wrapping_add(12).wrapping_add(slot.wrapping_mul(4));
                    let target_off = fetch_be_i32(mem, entry_addr)?;
                    jpc.wrapping_add(target_off as u32)
                }
            }

            // lookupswitch (O(log N) binary search over sorted match-offset pairs)
            0xAB => {
                let base = (jpc & !3).wrapping_add(4);
                let default_off = fetch_be_i32(mem, base)?;
                let npairs = fetch_be_i32(mem, base.wrapping_add(4))?;
                if npairs < 0 {
                    return Ok(None);
                }
                let key = tx.pop_u32(cpu, mem)? as i32;
                let mut lo = 0u32;
                let mut hi = npairs as u32;
                let mut matched_off: Option<i32> = None;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let pair_addr = base.wrapping_add(8).wrapping_add(mid.wrapping_mul(8));
                    let m = fetch_be_i32(mem, pair_addr)?;
                    match key.cmp(&m) {
                        Ordering::Equal => {
                            matched_off = Some(fetch_be_i32(mem, pair_addr.wrapping_add(4))?);
                            break;
                        }
                        Ordering::Less => hi = mid,
                        Ordering::Greater => lo = mid + 1,
                    }
                }
                let off = matched_off.unwrap_or(default_off);
                jpc.wrapping_add(off as u32)
            }

            // wide
            0xC4 => {
                let subop = fetch_u8(mem, jpc.wrapping_add(1))?;
                let idx = u32::from(fetch_be_u16(mem, jpc.wrapping_add(2))?);
                match subop {
                    0x15 | 0x17 | 0x19 => {
                        let val = tx.read_local_u32(cpu, mem, idx)?;
                        tx.push_u32(val);
                        jpc.wrapping_add(4)
                    }
                    0x16 | 0x18 => {
                        let lo = tx.read_local_u32(cpu, mem, idx)?;
                        let hi = tx.read_local_u32(cpu, mem, idx.wrapping_add(1))?;
                        tx.push_u32(lo);
                        tx.push_u32(hi);
                        jpc.wrapping_add(4)
                    }
                    0x36 | 0x38 | 0x3A => {
                        let val = tx.pop_u32(cpu, mem)?;
                        tx.write_local_u32(idx, val);
                        jpc.wrapping_add(4)
                    }
                    0x37 | 0x39 => {
                        let hi = tx.pop_u32(cpu, mem)?;
                        let lo = tx.pop_u32(cpu, mem)?;
                        tx.write_local_u32(idx, lo);
                        tx.write_local_u32(idx.wrapping_add(1), hi);
                        jpc.wrapping_add(4)
                    }
                    0x84 => {
                        let delta = fetch_be_i16(mem, jpc.wrapping_add(4))? as i32 as u32;
                        let cur = tx.read_local_u32(cpu, mem, idx)?;
                        tx.write_local_u32(idx, cur.wrapping_add(delta));
                        jpc.wrapping_add(6)
                    }
                    _ => return Ok(None),
                }
            }

            // ifnull, ifnonnull
            0xC6..=0xC7 => {
                let off = i32::from(fetch_be_i16(mem, jpc.wrapping_add(1))?);
                let v = tx.pop_u32(cpu, mem)?;
                let taken = if opcode == 0xC6 { v == 0 } else { v != 0 };
                if taken {
                    jpc.wrapping_add(off as u32)
                } else {
                    jpc.wrapping_add(3)
                }
            }

            // goto_w
            0xC8 => {
                let off = fetch_be_i32(mem, jpc.wrapping_add(1))?;
                jpc.wrapping_add(off as u32)
            }

            // All other opcodes flush the R0..R3 stack cache and dispatch to [R5 + opcode * 4].
            _ => return Ok(None),
        };

        Ok(Some(next_jpc))
    }
}
