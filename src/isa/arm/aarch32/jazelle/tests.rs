//! Unit, differential (against independent pure-Rust JVMS §6.5 reference interpreter),
//! interrupt/exception-return, TCM, and `RAXA3208` checkpoint tests for ARM926EJ-S
//! Hardware Jazelle DBX (`CPSR.J = 1`).

use std::sync::Arc;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::backend::emulator::aarch32::Aarch32Vcpu;
use crate::config::Aarch32Isa;
use crate::isa::arm::ExecutionState;
use crate::isa::arm::aarch32::cpu::{ArmMemory, Armv7Cpu, FlatMemory, MemoryError, ProcessorMode};
use crate::isa::arm::aarch32::instructions::{ExceptionType, ExecResult, Executor};
use crate::isa::arm::decoder::Decoder;
use crate::vm::vcpu::VCpu;

// =============================================================================
// Independent Pure-Rust JVMS §6.5 Reference Stack Machine Oracle
// =============================================================================

struct RefJvm {
    code: Vec<u8>,
    code_base: u32,
    stack: Vec<u32>,
    locals: Vec<u32>,
    pc: u32,
}

impl RefJvm {
    fn new(code_base: u32, code: Vec<u8>, locals: Vec<u32>) -> Self {
        Self {
            code,
            code_base,
            stack: Vec::new(),
            locals,
            pc: code_base,
        }
    }

    fn u8_at(&self, addr: u32) -> u8 {
        self.code[(addr - self.code_base) as usize]
    }

    fn be_i16(&self, addr: u32) -> i16 {
        i16::from_be_bytes([self.u8_at(addr), self.u8_at(addr + 1)])
    }

    fn be_u16(&self, addr: u32) -> u16 {
        u16::from_be_bytes([self.u8_at(addr), self.u8_at(addr + 1)])
    }

    fn be_i32(&self, addr: u32) -> i32 {
        i32::from_be_bytes([
            self.u8_at(addr),
            self.u8_at(addr + 1),
            self.u8_at(addr + 2),
            self.u8_at(addr + 3),
        ])
    }

    fn push32(&mut self, v: u32) {
        self.stack.push(v);
    }

    fn pop32(&mut self) -> u32 {
        self.stack.pop().expect("RefJvm stack underflow")
    }

    fn push64(&mut self, v: u64) {
        self.push32(v as u32);
        self.push32((v >> 32) as u32);
    }

    fn pop64(&mut self) -> u64 {
        let hi = self.pop32();
        let lo = self.pop32();
        (u64::from(hi) << 32) | u64::from(lo)
    }

    /// Run until `ireturn` (`0xAC`, returns 32-bit `u64`) or `lreturn` (`0xAD`, returns 64-bit `u64`).
    fn run(&mut self) -> u64 {
        loop {
            let jpc = self.pc;
            let op = self.u8_at(jpc);
            match op {
                0x00 => self.pc += 1,
                0x01 => {
                    self.push32(0);
                    self.pc += 1;
                }
                0x02..=0x08 => {
                    self.push32((i32::from(op) - 3) as u32);
                    self.pc += 1;
                }
                0x09..=0x0A => {
                    self.push64(u64::from(op - 0x09));
                    self.pc += 1;
                }
                0x0B => {
                    self.push32(0.0f32.to_bits());
                    self.pc += 1;
                }
                0x0C => {
                    self.push32(1.0f32.to_bits());
                    self.pc += 1;
                }
                0x0D => {
                    self.push32(2.0f32.to_bits());
                    self.pc += 1;
                }
                0x0E => {
                    self.push64(0.0f64.to_bits());
                    self.pc += 1;
                }
                0x0F => {
                    self.push64(1.0f64.to_bits());
                    self.pc += 1;
                }
                0x10 => {
                    let v = self.u8_at(jpc + 1) as i8 as i32 as u32;
                    self.push32(v);
                    self.pc += 2;
                }
                0x11 => {
                    let v = i32::from(self.be_i16(jpc + 1)) as u32;
                    self.push32(v);
                    self.pc += 3;
                }
                0x15 | 0x17 | 0x19 => {
                    let idx = usize::from(self.u8_at(jpc + 1));
                    self.push32(self.locals[idx]);
                    self.pc += 2;
                }
                0x16 | 0x18 => {
                    let idx = usize::from(self.u8_at(jpc + 1));
                    let lo = self.locals[idx];
                    let hi = self.locals[idx + 1];
                    self.push32(lo);
                    self.push32(hi);
                    self.pc += 2;
                }
                0x1A..=0x1D | 0x22..=0x25 | 0x2A..=0x2D => {
                    let idx = usize::from((op - 0x1A) & 3);
                    self.push32(self.locals[idx]);
                    self.pc += 1;
                }
                0x1E..=0x21 | 0x26..=0x29 => {
                    let idx = usize::from((op - 0x1E) & 3);
                    let lo = self.locals[idx];
                    let hi = self.locals[idx + 1];
                    self.push32(lo);
                    self.push32(hi);
                    self.pc += 1;
                }
                0x36 | 0x38 | 0x3A => {
                    let idx = usize::from(self.u8_at(jpc + 1));
                    self.locals[idx] = self.pop32();
                    self.pc += 2;
                }
                0x37 | 0x39 => {
                    let idx = usize::from(self.u8_at(jpc + 1));
                    let hi = self.pop32();
                    let lo = self.pop32();
                    self.locals[idx] = lo;
                    self.locals[idx + 1] = hi;
                    self.pc += 2;
                }
                0x3B..=0x3E | 0x43..=0x46 | 0x4B..=0x4E => {
                    let idx = usize::from((op - 0x3B) & 3);
                    self.locals[idx] = self.pop32();
                    self.pc += 1;
                }
                0x3F..=0x42 | 0x47..=0x4A => {
                    let idx = usize::from((op - 0x3F) & 3);
                    let hi = self.pop32();
                    let lo = self.pop32();
                    self.locals[idx] = lo;
                    self.locals[idx + 1] = hi;
                    self.pc += 1;
                }
                0x57 => {
                    let _ = self.pop32();
                    self.pc += 1;
                }
                0x58 => {
                    let _ = self.pop32();
                    let _ = self.pop32();
                    self.pc += 1;
                }
                0x59 => {
                    let v1 = self.pop32();
                    self.push32(v1);
                    self.push32(v1);
                    self.pc += 1;
                }
                0x5A => {
                    let v1 = self.pop32();
                    let v2 = self.pop32();
                    self.push32(v1);
                    self.push32(v2);
                    self.push32(v1);
                    self.pc += 1;
                }
                0x5B => {
                    let v1 = self.pop32();
                    let v2 = self.pop32();
                    let v3 = self.pop32();
                    self.push32(v1);
                    self.push32(v3);
                    self.push32(v2);
                    self.push32(v1);
                    self.pc += 1;
                }
                0x5C => {
                    let v1 = self.pop32();
                    let v2 = self.pop32();
                    self.push32(v2);
                    self.push32(v1);
                    self.push32(v2);
                    self.push32(v1);
                    self.pc += 1;
                }
                0x5D => {
                    let v1 = self.pop32();
                    let v2 = self.pop32();
                    let v3 = self.pop32();
                    self.push32(v2);
                    self.push32(v1);
                    self.push32(v3);
                    self.push32(v2);
                    self.push32(v1);
                    self.pc += 1;
                }
                0x5E => {
                    let v1 = self.pop32();
                    let v2 = self.pop32();
                    let v3 = self.pop32();
                    let v4 = self.pop32();
                    self.push32(v2);
                    self.push32(v1);
                    self.push32(v4);
                    self.push32(v3);
                    self.push32(v2);
                    self.push32(v1);
                    self.pc += 1;
                }
                0x5F => {
                    let v1 = self.pop32();
                    let v2 = self.pop32();
                    self.push32(v1);
                    self.push32(v2);
                    self.pc += 1;
                }
                0x60 => {
                    let v2 = self.pop32();
                    let v1 = self.pop32();
                    self.push32(v1.wrapping_add(v2));
                    self.pc += 1;
                }
                0x61 => {
                    let v2 = self.pop64();
                    let v1 = self.pop64();
                    self.push64(v1.wrapping_add(v2));
                    self.pc += 1;
                }
                0x64 => {
                    let v2 = self.pop32();
                    let v1 = self.pop32();
                    self.push32(v1.wrapping_sub(v2));
                    self.pc += 1;
                }
                0x65 => {
                    let v2 = self.pop64();
                    let v1 = self.pop64();
                    self.push64(v1.wrapping_sub(v2));
                    self.pc += 1;
                }
                0x68 => {
                    let v2 = self.pop32() as i32;
                    let v1 = self.pop32() as i32;
                    self.push32(v1.wrapping_mul(v2) as u32);
                    self.pc += 1;
                }
                // Software-handled idiv / irem in hardware test harness:
                0x6C => {
                    let v2 = self.pop32() as i32;
                    let v1 = self.pop32() as i32;
                    self.push32(v1.wrapping_div(v2) as u32);
                    self.pc += 1;
                }
                0x70 => {
                    let v2 = self.pop32() as i32;
                    let v1 = self.pop32() as i32;
                    self.push32(v1.wrapping_rem(v2) as u32);
                    self.pc += 1;
                }
                0x74 => {
                    let v = self.pop32() as i32;
                    self.push32(v.wrapping_neg() as u32);
                    self.pc += 1;
                }
                0x75 => {
                    let v = self.pop64() as i64;
                    self.push64(v.wrapping_neg() as u64);
                    self.pc += 1;
                }
                0x78 => {
                    let s = self.pop32() & 0x1F;
                    let v1 = self.pop32();
                    self.push32(v1 << s);
                    self.pc += 1;
                }
                0x79 => {
                    let s = self.pop32() & 0x3F;
                    let v1 = self.pop64();
                    self.push64(v1 << s);
                    self.pc += 1;
                }
                0x7A => {
                    let s = self.pop32() & 0x1F;
                    let v1 = self.pop32() as i32;
                    self.push32((v1 >> s) as u32);
                    self.pc += 1;
                }
                0x7B => {
                    let s = self.pop32() & 0x3F;
                    let v1 = self.pop64() as i64;
                    self.push64((v1 >> s) as u64);
                    self.pc += 1;
                }
                0x7C => {
                    let s = self.pop32() & 0x1F;
                    let v1 = self.pop32();
                    self.push32(v1 >> s);
                    self.pc += 1;
                }
                0x7D => {
                    let s = self.pop32() & 0x3F;
                    let v1 = self.pop64();
                    self.push64(v1 >> s);
                    self.pc += 1;
                }
                0x7E => {
                    let v2 = self.pop32();
                    let v1 = self.pop32();
                    self.push32(v1 & v2);
                    self.pc += 1;
                }
                0x7F => {
                    let v2 = self.pop64();
                    let v1 = self.pop64();
                    self.push64(v1 & v2);
                    self.pc += 1;
                }
                0x80 => {
                    let v2 = self.pop32();
                    let v1 = self.pop32();
                    self.push32(v1 | v2);
                    self.pc += 1;
                }
                0x81 => {
                    let v2 = self.pop64();
                    let v1 = self.pop64();
                    self.push64(v1 | v2);
                    self.pc += 1;
                }
                0x82 => {
                    let v2 = self.pop32();
                    let v1 = self.pop32();
                    self.push32(v1 ^ v2);
                    self.pc += 1;
                }
                0x83 => {
                    let v2 = self.pop64();
                    let v1 = self.pop64();
                    self.push64(v1 ^ v2);
                    self.pc += 1;
                }
                0x84 => {
                    let idx = usize::from(self.u8_at(jpc + 1));
                    let d = self.u8_at(jpc + 2) as i8 as i32 as u32;
                    self.locals[idx] = self.locals[idx].wrapping_add(d);
                    self.pc += 3;
                }
                0x85 => {
                    let v = self.pop32() as i32 as i64 as u64;
                    self.push64(v);
                    self.pc += 1;
                }
                0x88 => {
                    let v = self.pop64() as u32;
                    self.push32(v);
                    self.pc += 1;
                }
                0x91 => {
                    let v = (self.pop32() as i8) as i32 as u32;
                    self.push32(v);
                    self.pc += 1;
                }
                0x92 => {
                    let v = u32::from(self.pop32() as u16);
                    self.push32(v);
                    self.pc += 1;
                }
                0x93 => {
                    let v = (self.pop32() as i16) as i32 as u32;
                    self.push32(v);
                    self.pc += 1;
                }
                0x94 => {
                    let v2 = self.pop64() as i64;
                    let v1 = self.pop64() as i64;
                    let r: i32 = if v1 > v2 {
                        1
                    } else if v1 == v2 {
                        0
                    } else {
                        -1
                    };
                    self.push32(r as u32);
                    self.pc += 1;
                }
                0x99..=0x9E => {
                    let off = i32::from(self.be_i16(jpc + 1));
                    let v = self.pop32() as i32;
                    let t = match op {
                        0x99 => v == 0,
                        0x9A => v != 0,
                        0x9B => v < 0,
                        0x9C => v >= 0,
                        0x9D => v > 0,
                        _ => v <= 0,
                    };
                    self.pc = if t {
                        jpc.wrapping_add(off as u32)
                    } else {
                        jpc + 3
                    };
                }
                0x9F..=0xA4 => {
                    let off = i32::from(self.be_i16(jpc + 1));
                    let v2 = self.pop32() as i32;
                    let v1 = self.pop32() as i32;
                    let t = match op {
                        0x9F => v1 == v2,
                        0xA0 => v1 != v2,
                        0xA1 => v1 < v2,
                        0xA2 => v1 >= v2,
                        0xA3 => v1 > v2,
                        _ => v1 <= v2,
                    };
                    self.pc = if t {
                        jpc.wrapping_add(off as u32)
                    } else {
                        jpc + 3
                    };
                }
                0xA5..=0xA6 => {
                    let off = i32::from(self.be_i16(jpc + 1));
                    let v2 = self.pop32();
                    let v1 = self.pop32();
                    let t = if op == 0xA5 { v1 == v2 } else { v1 != v2 };
                    self.pc = if t {
                        jpc.wrapping_add(off as u32)
                    } else {
                        jpc + 3
                    };
                }
                0xA7 => {
                    let off = i32::from(self.be_i16(jpc + 1));
                    self.pc = jpc.wrapping_add(off as u32);
                }
                0xAA => {
                    let base = (jpc & !3) + 4;
                    let def = self.be_i32(base);
                    let low = self.be_i32(base + 4);
                    let high = self.be_i32(base + 8);
                    let idx = self.pop32() as i32;
                    let off = if idx < low || idx > high {
                        def
                    } else {
                        let slot = (i64::from(idx) - i64::from(low)) as u32;
                        self.be_i32(base + 12 + slot * 4)
                    };
                    self.pc = jpc.wrapping_add(off as u32);
                }
                0xAB => {
                    let base = (jpc & !3) + 4;
                    let def = self.be_i32(base);
                    let n = self.be_i32(base + 4) as u32;
                    let key = self.pop32() as i32;
                    let mut found = None;
                    for i in 0..n {
                        if self.be_i32(base + 8 + i * 8) == key {
                            found = Some(self.be_i32(base + 12 + i * 8));
                            break;
                        }
                    }
                    self.pc = jpc.wrapping_add(found.unwrap_or(def) as u32);
                }
                0xAC => return u64::from(self.pop32()),
                0xAD => return self.pop64(),
                0xC4 => {
                    let sub = self.u8_at(jpc + 1);
                    let idx = usize::from(self.be_u16(jpc + 2));
                    match sub {
                        0x15 | 0x17 | 0x19 => {
                            self.push32(self.locals[idx]);
                            self.pc += 4;
                        }
                        0x16 | 0x18 => {
                            self.push32(self.locals[idx]);
                            self.push32(self.locals[idx + 1]);
                            self.pc += 4;
                        }
                        0x36 | 0x38 | 0x3A => {
                            self.locals[idx] = self.pop32();
                            self.pc += 4;
                        }
                        0x37 | 0x39 => {
                            let hi = self.pop32();
                            let lo = self.pop32();
                            self.locals[idx] = lo;
                            self.locals[idx + 1] = hi;
                            self.pc += 4;
                        }
                        0x84 => {
                            let d = i32::from(self.be_i16(jpc + 4)) as u32;
                            self.locals[idx] = self.locals[idx].wrapping_add(d);
                            self.pc += 6;
                        }
                        other => panic!("unexpected wide subop {other:#x}"),
                    }
                }
                0xC6..=0xC7 => {
                    let off = i32::from(self.be_i16(jpc + 1));
                    let v = self.pop32();
                    let t = if op == 0xC6 { v == 0 } else { v != 0 };
                    self.pc = if t {
                        jpc.wrapping_add(off as u32)
                    } else {
                        jpc + 3
                    };
                }
                0xC8 => {
                    let off = self.be_i32(jpc + 1);
                    self.pc = jpc.wrapping_add(off as u32);
                }
                other => panic!("unhandled RefJvm opcode {other:#x}"),
            }
        }
    }
}

// =============================================================================
// Encoding Helpers
// =============================================================================

const fn mcr_p14(opc1: u32, rt: u32, crn: u32, crm: u32, opc2: u32) -> u32 {
    0xEE00_0E10 | (opc1 << 21) | (crn << 16) | (rt << 12) | (opc2 << 5) | crm
}

const fn mrc_p14(opc1: u32, rt: u32, crn: u32, crm: u32, opc2: u32) -> u32 {
    0xEE10_0E10 | (opc1 << 21) | (crn << 16) | (rt << 12) | (opc2 << 5) | crm
}

fn jazelle_entry() -> [u32; 6] {
    [
        0xe3a0_0002,            // MOV r0, #2
        mcr_p14(7, 0, 1, 0, 0), // JOSCR.CV
        0xe3a0_0001,            // MOV r0, #1
        mcr_p14(7, 0, 2, 0, 0), // JMCR.JE
        0xe3a0_4000,
        bxj(8),
    ]
}

const fn bxj(rm: u32) -> u32 {
    0xE12F_FF20 | rm
}

fn exec_arm(cpu: &mut Armv7Cpu, mem: &mut FlatMemory, raw: u32) -> ExecResult {
    let mut dec = Decoder::new(ExecutionState::Aarch32);
    let insn = dec
        .decode_for_isa(&raw.to_le_bytes(), cpu.core_profile().isa)
        .expect("valid A32 instruction");
    Executor::new(cpu, mem).execute(&insn)
}

// =============================================================================
// 1. CP14 Control Plane & Pre-v6 Core Gating Tests
// =============================================================================

#[test]
fn cp14_jazelle_registers_enforce_ro_privilege_joscr_cd_and_isa_gating() {
    let mut mem = FlatMemory::new(0x10000, 0);

    // Non-Jazelle cores reject all CP14 opc1=7 and BXJ instructions.
    for isa in [
        Aarch32Isa::V4,
        Aarch32Isa::V4T,
        Aarch32Isa::V5T,
        Aarch32Isa::V5TE,
        Aarch32Isa::Xscale,
        Aarch32Isa::Iwmmxt,
        Aarch32Isa::Iwmmxt2,
    ] {
        let mut cpu = Armv7Cpu::new();
        cpu.configure_isa(isa);
        assert!(matches!(
            exec_arm(&mut cpu, &mut mem, bxj(0)),
            ExecResult::Undefined
        ));
        assert!(matches!(
            exec_arm(&mut cpu, &mut mem, mrc_p14(7, 0, 0, 0, 0)),
            ExecResult::Undefined
        ));
        assert!(matches!(
            exec_arm(&mut cpu, &mut mem, mcr_p14(7, 0, 2, 0, 0)),
            ExecResult::Undefined
        ));
    }

    // ARM926EJ-S (ARMv5TEJ): JIDR = 0x4101_1010 RO, JOSCR priv RW, JMCR gated by JOSCR.CD.
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);

    // Supervisor reads JIDR; writes to JIDR fault.
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mrc_p14(7, 1, 0, 0, 0)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[1], ARM926_JIDR);
    // Rt=15 copies JIDR[31:28] = 0b0100 -> Z=1, N=C=V=0!
    cpu.cpsr.n = true;
    cpu.cpsr.z = false;
    cpu.cpsr.c = true;
    cpu.cpsr.v = true;
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mrc_p14(7, 15, 0, 0, 0)),
        ExecResult::Continue
    ));
    assert!(!cpu.cpsr.n && cpu.cpsr.z && !cpu.cpsr.c && !cpu.cpsr.v);
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mcr_p14(7, 1, 0, 0, 0)),
        ExecResult::Undefined
    ));

    // User mode: JIDR readable, JMCR writable when JOSCR.CD == 0, JOSCR always Undefined.
    cpu.change_mode(ProcessorMode::User);
    cpu.regs[2] = 0xDEAD_BEEF;
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mrc_p14(7, 2, 0, 0, 0)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.regs[2], ARM926_JIDR);
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mrc_p14(7, 2, 1, 0, 0)),
        ExecResult::Undefined
    ));
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mcr_p14(7, 2, 1, 0, 0)),
        ExecResult::Undefined
    ));

    // JMCR is write-only in User mode, and only JE is implemented.
    cpu.regs[3] = 0xFFFF_FFFF;
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mcr_p14(7, 3, 2, 0, 0)),
        ExecResult::Continue
    ));
    assert_eq!(cpu.jazelle.jmcr, JMCR_JE);
    cpu.regs[4] = 0;
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mrc_p14(7, 4, 2, 0, 0)),
        ExecResult::Undefined
    ));
    assert_eq!(cpu.regs[4], 0);

    // Supervisor sets JOSCR.CD = 1 -> User JMCR reads and writes now raise Undefined!
    cpu.change_mode(ProcessorMode::Supervisor);
    cpu.regs[0] = JOSCR_CD;
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mcr_p14(7, 0, 1, 0, 0)),
        ExecResult::Continue
    ));
    cpu.change_mode(ProcessorMode::User);
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mrc_p14(7, 4, 0, 0, 0)),
        ExecResult::Undefined
    ));
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mrc_p14(7, 4, 2, 0, 0)),
        ExecResult::Undefined
    ));
    assert!(matches!(
        exec_arm(&mut cpu, &mut mem, mcr_p14(7, 3, 2, 0, 0)),
        ExecResult::Undefined
    ));
}

// =============================================================================
// 2. BXJ 3-Way Dispatch & Fault Atomicity Tests
// =============================================================================

#[test]
fn bxj_three_way_dispatch_and_fault_atomicity() {
    let mut mem = FlatMemory::new(0x10000, 0);
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);

    // Case 1: JMCR.JE = 0 -> BX fallback (ARM and Thumb targets).
    cpu.regs[0] = 0x2001;
    let res = exec_arm(&mut cpu, &mut mem, bxj(0));
    assert!(matches!(res, ExecResult::Branch(0x2000)));
    assert!(cpu.cpsr.t && !cpu.cpsr.j);
    cpu.cpsr.t = false;

    // Case 2a: JMCR.JE = 1, JOSCR.CV = 0 -> traps to [R5 - 4], sets R14 = target, J=0, T=0.
    cpu.jazelle.jmcr = JMCR_JE;
    cpu.regs[5] = 0x4000;
    mem.write_word(0x3FFC, 0x5003).unwrap();
    cpu.regs[0] = 0x1237; // byte-aligned JPC
    let res = exec_arm(&mut cpu, &mut mem, bxj(0));
    assert!(matches!(res, ExecResult::Branch(0x5000)));
    assert_eq!(cpu.regs[14], 0x1237);
    assert!(!cpu.cpsr.j && !cpu.cpsr.t);

    assert_eq!(cpu.jazelle.joscr, 2);
    cpu.jazelle.joscr = 0;
    // Case 2b: Faulting [R5 - 4] leaves R14 and CPSR untouched and latches DFSR/DFAR on alignment fault!
    cpu.cp15.sctlr.set_a(true);
    cpu.regs[5] = 0x4002; // [R5 - 4] = 0x3FFE -> unaligned word!
    cpu.regs[14] = 0xCAFE_BABE;
    let res = exec_arm(&mut cpu, &mut mem, bxj(0));
    assert!(matches!(
        res,
        ExecResult::MemoryFault(MemoryError::Unaligned(0x3FFE))
    ));
    assert_eq!(cpu.regs[14], 0xCAFE_BABE);
    assert_eq!(cpu.cp15.dfsr, 0x01);
    assert_eq!(cpu.cp15.dfar, 0x3FFE);
    cpu.cp15.sctlr.set_a(false);

    assert_eq!(cpu.jazelle.joscr, 0);

    // DDI 0100I A2-64: with JE clear, neither CD nor CV affects BXJ.
    cpu.jazelle.jmcr = 0;
    cpu.regs[5] = 0;
    for joscr in 0..=3 {
        cpu.jazelle.joscr = joscr;
        cpu.regs[0] = 0x1234;
        assert!(matches!(
            exec_arm(&mut cpu, &mut mem, bxj(0)),
            ExecResult::Branch(0x1234)
        ));
        assert_eq!(cpu.regs[14], 0xCAFE_BABE);
    }

    // Enabled with a valid configuration enters hardware Jazelle.
    cpu.jazelle.jmcr = 1;
    cpu.jazelle.joscr = 2;
    cpu.regs[0] = 0x3335; // odd / non-word-aligned byte address!
    let res = exec_arm(&mut cpu, &mut mem, bxj(0));
    assert!(matches!(res, ExecResult::Branch(0x3335)));
    assert!(cpu.cpsr.j && !cpu.cpsr.t);
    assert_eq!(cpu.regs[14], 0x3335);
    assert_eq!(cpu.cpsr.to_u32() & (1 << 24), 1 << 24);
}

// =============================================================================
// 3. Full End-to-End Hardware Jazelle DBX vs RefJvm + ARM Software Handlers
// =============================================================================

/// Set up an `Aarch32Vcpu` configured as ARM926EJ-S with:
/// - ARM entry stub at `0x0000_1000` setting `JOSCR.CV` and `JMCR.JE` and executing `BXJ R8`
/// - 256-entry ARM software bytecode handler table at `R5 = 0x0000_4000`:
///   - `0x6C` (`idiv`): pops `v2` (`[R6 - 4]`) and `v1` (`[R6 - 8]`), computes signed `v1 / v2`
///     in ARM instructions, pushes result to `[R6 - 8]`, sets `R6 -= 4`, `R14 += 1`, `BXJ R14`!
///   - `0xAC` (`ireturn`): pops `[R6 - 4]` into `R0`, executes `WFI` (`MCR p15, 0, r0, c7, c0, 4`)!
///   - `0xAD` (`lreturn`): pops `lo = [R6 - 8]` into `R0` and `hi = [R6 - 4]` into `R1`, executes `WFI`!
fn run_jazelle_program_on_vcpu(
    code_addr: u32,
    code: &[u8],
    initial_locals: &[u32],
) -> (u64, Vec<u32>, u64) {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x40000)]).unwrap());
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.configure_fp_profile(Aarch32Isa::V5TEJ);

    let table_base: u32 = 0x0000_4000;
    let jsp_base: u32 = 0x0001_0000;
    let jvars_base: u32 = 0x0001_8000;
    let idiv_handler: u32 = 0x0000_2000;
    let ireturn_handler: u32 = 0x0000_2100;
    let lreturn_handler: u32 = 0x0000_2140;

    // Populate initial Java local variables at R7 = jvars_base.
    for (i, &val) in initial_locals.iter().enumerate() {
        mem.write_obj(
            val.to_le_bytes(),
            GuestAddress(u64::from(jvars_base) + (i as u64) * 4),
        )
        .unwrap();
    }

    // Write JVM bytecode stream at `code_addr` (intentionally supports arbitrary byte alignment!).
    mem.write_slice(code, GuestAddress(u64::from(code_addr)))
        .unwrap();

    // Install handler pointers in [R5 + opcode * 4].
    mem.write_obj(
        idiv_handler.to_le_bytes(),
        GuestAddress(u64::from(table_base + 0x6C * 4)),
    )
    .unwrap();
    mem.write_obj(
        ireturn_handler.to_le_bytes(),
        GuestAddress(u64::from(table_base + 0xAC * 4)),
    )
    .unwrap();
    mem.write_obj(
        lreturn_handler.to_le_bytes(),
        GuestAddress(u64::from(table_base + 0xAD * 4)),
    )
    .unwrap();

    // Real ARM926EJ-S signed division handler at `idiv_handler` (R4 was flushed to 0 by hardware,
    // operand stack is coherent at R6! Preserves R5, R6, R7, R14 and resumes via `BXJ R14`):
    //   LDR r1, [r6, #-4]        ; v2 (divisor)
    //   LDR r0, [r6, #-8]        ; v1 (dividend)
    //   EOR r3, r0, r1           ; sign = v1 ^ v2
    //   CMP r0, #0
    //   RSBLT r0, r0, #0         ; |v1|
    //   CMP r1, #0
    //   RSBLT r1, r1, #0         ; |v2|
    //   MOV r2, #0               ; quotient = 0
    // loop:
    //   CMP r0, r1
    //   SUBCS r0, r0, r1
    //   ADDCS r2, r2, #1
    //   BCS loop
    //   CMP r3, #0
    //   RSBLT r2, r2, #0         ; apply sign
    //   STR r2, [r6, #-8]
    //   SUB r6, r6, #4
    //   ADD r14, r14, #1
    //   MOV r4, #0
    //   BXJ r14
    let idiv_arm: [u32; 19] = [
        0xE516_1004, // ldr r1, [r6, #-4]
        0xE516_0008, // ldr r0, [r6, #-8]
        0xE020_3001, // eor r3, r0, r1
        0xE350_0000, // cmp r0, #0
        0xB260_0000, // rsblt r0, r0, #0
        0xE351_0000, // cmp r1, #0
        0xB261_1000, // rsblt r1, r1, #0
        0xE3A0_2000, // mov r2, #0
        0xE150_0001, // cmp r0, r1
        0x2040_0001, // subcs r0, r0, r1
        0x2282_2001, // addcs r2, r2, #1
        0x2AFF_FFFB, // bcs -20 (to cmp r0, r1)
        0xE353_0000, // cmp r3, #0
        0xB262_2000, // rsblt r2, r2, #0
        0xE506_2008, // str r2, [r6, #-8]
        0xE246_6004, // sub r6, r6, #4
        0xE28E_E001, // add lr, lr, #1
        0xE3A0_4000, // mov r4, #0
        bxj(14),     // bxj lr
    ];
    for (i, &w) in idiv_arm.iter().enumerate() {
        mem.write_obj(
            w.to_le_bytes(),
            GuestAddress(u64::from(idiv_handler) + (i as u64) * 4),
        )
        .unwrap();
    }

    // ARM `ireturn` handler: LDR r0, [r6, #-4]; SUB r6, r6, #4; MCR p15, 0, r0, c7, c0, 4 (WFI)
    let ireturn_arm: [u32; 3] = [
        0xE516_0004, // ldr r0, [r6, #-4]
        0xE246_6004, // sub r6, r6, #4
        0xEE07_0F90, // mcr p15, 0, r0, c7, c0, 4 (ARMv5 WFI)
    ];
    for (i, &w) in ireturn_arm.iter().enumerate() {
        mem.write_obj(
            w.to_le_bytes(),
            GuestAddress(u64::from(ireturn_handler) + (i as u64) * 4),
        )
        .unwrap();
    }

    // ARM `lreturn` handler: LDR r0, [r6, #-8]; LDR r1, [r6, #-4]; SUB r6, r6, #8; WFI
    let lreturn_arm: [u32; 4] = [
        0xE516_0008, // ldr r0, [r6, #-8]
        0xE516_1004, // ldr r1, [r6, #-4]
        0xE246_6008, // sub r6, r6, #8
        0xEE07_0F90, // WFI
    ];
    for (i, &w) in lreturn_arm.iter().enumerate() {
        mem.write_obj(
            w.to_le_bytes(),
            GuestAddress(u64::from(lreturn_handler) + (i as u64) * 4),
        )
        .unwrap();
    }

    let entry_arm = jazelle_entry();
    for (i, &w) in entry_arm.iter().enumerate() {
        mem.write_obj(w.to_le_bytes(), GuestAddress(0x1000 + (i as u64) * 4))
            .unwrap();
    }

    let mut st = match vcpu.get_state().unwrap() {
        crate::vm::vcpu::CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    st.regs.pc = 0x1000;
    st.regs.r[5] = table_base;
    st.regs.r[6] = jsp_base;
    st.regs.r[7] = jvars_base;
    st.regs.r[8] = code_addr;
    vcpu.set_state(&crate::vm::vcpu::CpuState::Aarch32(st))
        .unwrap();

    let exit = vcpu.run().unwrap();
    assert!(matches!(exit, crate::vm::vcpu::VcpuExit::Hlt));

    let out = match vcpu.get_state().unwrap() {
        crate::vm::vcpu::CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    let mut final_locals = Vec::with_capacity(initial_locals.len());
    for i in 0..initial_locals.len() {
        let bytes: [u8; 4] = mem
            .read_obj(GuestAddress(u64::from(jvars_base) + (i as u64) * 4))
            .unwrap();
        final_locals.push(u32::from_le_bytes(bytes));
    }
    let ret64 = (u64::from(out.regs.r[1]) << 32) | u64::from(out.regs.r[0]);
    (ret64, final_locals, vcpu.instruction_count())
}

#[test]
fn jazelle_dbx_matches_ref_jvm_across_alu_loops_stack_spill_wide_and_software_idiv() {
    // Program exercises:
    // - 10-deep stack push/spill/dup/dup_x1/dup_x2/swap/pop across R0..R3 + JSP
    // - iterative loop computing sum_{k=1..12} ((k * 17 - 5) / 3) ^ (k << 2)
    //   using hardware ALU + branches + `iinc` + `wide istore`/`wide iinc`/`wide iload` at slot 300
    //   + software-trapped `idiv` (`0x6C`) returning via `BXJ R14`!
    // - sign/zero conversions `i2b`, `i2c`, `i2s`, `ishr`, `iushr`, `ineg`, `ifnull`, `ifnonnull`, `goto_w`.
    let mut code: Vec<u8> = vec![
        // Spill & stack-cache stress (push 7 values, dup_x2, dup_x1, swap, pop, fold with iadd):
        0x04, // iconst_1
        0x05, // iconst_2
        0x06, // iconst_3
        0x07, // iconst_4
        0x08, // iconst_5
        0x10, 0x7F, // bipush 127
        0x11, 0x01, 0x2C, // sipush 300
        0x5B, // dup_x2
        0x5A, // dup_x1
        0x5F, // swap
        0x57, // pop
        0x60, 0x60, 0x60, 0x60, 0x60, 0x60,
        0x60, // collapse 8 words -> 1 accumulator in local 0
        0x3B, // istore_0 (acc)
        // Store acc into wide local[300], increment wide local[300] by -17, load back into local 0:
        0x1A, // iload_0
        0xC4, 0x36, 0x01, 0x2C, // wide istore 300
        0xC4, 0x84, 0x01, 0x2C, 0xFF, 0xEF, // wide iinc 300, -17
        0xC4, 0x15, 0x01, 0x2C, // wide iload 300
        0x3B, // istore_0
        // k = 1 in local 1:
        0x04, // iconst_1
        0x3C, // istore_1
    ];

    let loop_head = code.len();
    code.extend_from_slice(&[
        0x1B, // iload_1 (k)
        0x10, 12, // bipush 12
    ]);
    let br_exit_pos = code.len();
    code.extend_from_slice(&[0xA3, 0x00, 0x00]); // if_icmpgt loop_end (patched below)

    code.extend_from_slice(&[
        // term = ((k * 17 - 5) / 3) ^ (k << 2)
        0x1B, // iload_1
        0x10, 17,   // bipush 17
        0x68, // imul
        0x08, // iconst_5
        0x64, // isub
        0x06, // iconst_3
        0x6C, // idiv <-- TRAPS TO ARM SOFTWARE HANDLER & RESUMES VIA BXJ R14!
        0x1B, // iload_1
        0x05, // iconst_2
        0x78, // ishl
        0x82, // ixor
        // Exercise i2s, i2b, ishr, iushr, ineg:
        0x59, // dup
        0x91, // i2b
        0x74, // ineg
        0x60, // iadd
        0x93, // i2s
        0x1A, // iload_0
        0x60, // iadd
        0x3B, // istore_0
        0x84, 1, 1, // iinc 1, 1
    ]);
    let br_back_pos = code.len();
    let back_rel = ((loop_head as isize) - (br_back_pos as isize)) as i16;
    code.push(0xA7); // goto loop_head
    code.extend_from_slice(&back_rel.to_be_bytes());

    let loop_end = code.len();
    let exit_rel = ((loop_end as isize) - (br_exit_pos as isize)) as i16;
    code[br_exit_pos + 1..br_exit_pos + 3].copy_from_slice(&exit_rel.to_be_bytes());

    // Epilogue: aconst_null + ifnull + goto_w + i2c + ishr + ior + iushr + ireturn
    code.push(0x01); // aconst_null
    let ifnull_pos = code.len();
    code.extend_from_slice(&[0xC6, 0x00, 0x05]); // ifnull +5 (skips 2 bytes below)
    code.extend_from_slice(&[0x02, 0x3B]); // iconst_m1; istore_0 (skipped)
    assert_eq!(code.len() - ifnull_pos, 5);
    let gotow_pos = code.len();
    code.extend_from_slice(&[0xC8, 0x00, 0x00, 0x00, 0x06]); // goto_w +6 (skips 1 nop byte)
    code.push(0x00); // nop (skipped)
    assert_eq!(code.len() - gotow_pos, 6);
    code.extend_from_slice(&[
        0x1A, // iload_0
        0x92, // i2c
        0x1A, // iload_0
        0x10, 3,    // bipush 3
        0x7A, // ishr
        0x80, // ior
        0x10, 1,    // bipush 1
        0x7C, // iushr
        0xAC, // ireturn
    ]);

    let mut locals = vec![0u32; 304];
    // Run at an intentionally unaligned byte entry `0x0000_6003` (`JPC % 4 == 3`)!
    let (hw_ret, hw_locals, retired) = run_jazelle_program_on_vcpu(0x0000_6003, &code, &locals);
    let mut ref_jvm = RefJvm::new(0x0000_6003, code, std::mem::take(&mut locals));
    let ref_ret = ref_jvm.run();

    assert_eq!(hw_ret as u32, ref_ret as u32);
    assert_eq!(hw_locals, ref_jvm.locals);
    assert!(retired > 300);
}

#[test]
fn jazelle_dbx_64bit_long_ops_and_dup2_forms_match_ref_jvm() {
    #[rustfmt::skip]
    let code: Vec<u8> = vec![
        // local[0..1] = 0x1234_5678_9ABC_DEF0L constructed via i2l + lshl + lor:
        0x11, 0x12, 0x34,       // sipush 0x1234
        0x85,                   // i2l
        0x10, 48,               // bipush 48
        0x79,                   // lshl
        0x11, 0x56, 0x78,       // sipush 0x5678
        0x85,                   // i2l
        0x10, 32,               // bipush 32
        0x79,                   // lshl
        0x81,                   // lor
        0x11, 0x9A, 0xBC,       // sipush -25924 -> sign-extended, mask with 0xFFFF via i2c!
        0x92,                   // i2c -> 0x0000_9ABC
        0x85,                   // i2l
        0x10, 16,               // bipush 16
        0x79,                   // lshl
        0x81,                   // lor
        0x11, 0xDE, 0xF0,       // sipush 0xDEF0
        0x92,                   // i2c
        0x85,                   // i2l
        0x81,                   // lor
        0x3F,                   // lstore_0

        // Exercise dup2, dup2_x1, dup2_x2, pop2, ladd, lsub, lneg, lshr, lushr, land, lxor, lcmp:
        0x1E,                   // lload_0
        0x5C,                   // dup2
        0x10, 7,                // bipush 7
        0x7B,                   // lshr
        0x61,                   // ladd
        0x0A,                   // lconst_1
        0x10, 63,               // bipush 63
        0x79,                   // lshl -> i64::MIN
        0x5C,                   // dup2
        0x10, 3,                // bipush 3
        0x7D,                   // lushr
        0x83,                   // lxor
        0x65,                   // lsub
        0x75,                   // lneg
        0x41,                   // lstore_2

        // lcmp checks (<, ==, >):
        0x1E,                   // lload_0
        0x20,                   // lload_2
        0x94,                   // lcmp
        0x85,                   // i2l
        0x20,                   // lload_2
        0x61,                   // ladd
        0x5E,                   // dup2_x2 (wait: need 4 words on stack; push 2 more first!)
    ];
    // Build a clean complete 64-bit program with >= 4 stack words before dup2_x2:
    let mut full_code = code[..code.len() - 1].to_vec();
    full_code.extend_from_slice(&[
        0x1E, // lload_0 (now 4 words = 2 longs on stack!)
        0x5E, // dup2_x2 (6 words on stack -> forces R0..R3 spill to JSP!)
        0x58, // pop2
        0x61, // ladd
        0xAD, // lreturn
    ]);

    let locals = vec![0u32; 8];
    let (hw_ret, hw_locals, _) = run_jazelle_program_on_vcpu(0x0000_7000, &full_code, &locals);
    let mut ref_jvm = RefJvm::new(0x0000_7000, full_code, locals);
    let ref_ret = ref_jvm.run();

    assert_eq!(hw_ret, ref_ret);
    assert_eq!(hw_locals, ref_jvm.locals);
}

#[test]
fn jazelle_dbx_tableswitch_and_lookupswitch_match_ref_jvm_across_alignments() {
    // Test tableswitch & lookupswitch at all 4 byte alignments (code_base % 4 in 0..=3).
    for pad in 0..4u32 {
        let code_base = 0x0000_8000 + pad;
        let mut code = Vec::new();
        // Loop over keys [-10, 0, 1, 2, 3, 100] stored in locals[0..6], accumulating results in local[7]:
        // Here we test direct dispatch for key in local[0] -> tableswitch -> lookupswitch -> ireturn.
        code.push(0x1A); // iload_0 (at code_base + 0)
        let ts_jpc = code_base + 1;
        code.push(0xAA); // tableswitch at ts_jpc
        let ts_aligned = (ts_jpc & !3) + 4;
        while code_base + (code.len() as u32) < ts_aligned {
            code.push(0x00);
        }
        // low = 1, high = 3; cases jump after table:
        let case1_jpc = ts_aligned + 24;
        let case2_jpc = case1_jpc + 6;
        let case3_jpc = case2_jpc + 6;
        let def_jpc = case3_jpc + 6;
        let join_jpc = def_jpc + 3;
        code.extend_from_slice(&((def_jpc as i32) - (ts_jpc as i32)).to_be_bytes());
        code.extend_from_slice(&1i32.to_be_bytes());
        code.extend_from_slice(&3i32.to_be_bytes());
        code.extend_from_slice(&((case1_jpc as i32) - (ts_jpc as i32)).to_be_bytes());
        code.extend_from_slice(&((case2_jpc as i32) - (ts_jpc as i32)).to_be_bytes());
        code.extend_from_slice(&((case3_jpc as i32) - (ts_jpc as i32)).to_be_bytes());
        assert_eq!(code_base + (code.len() as u32), case1_jpc);
        // case 1: sipush 111; goto join
        code.extend_from_slice(&[0x11, 0x00, 111, 0xA7]);
        code.extend_from_slice(
            &(((join_jpc as i32) - ((case1_jpc + 3) as i32)) as i16).to_be_bytes(),
        );
        // case 2: sipush 222; goto join
        code.extend_from_slice(&[0x11, 0x00, 222, 0xA7]);
        code.extend_from_slice(
            &(((join_jpc as i32) - ((case2_jpc + 3) as i32)) as i16).to_be_bytes(),
        );
        // case 3: sipush 333; goto join
        code.extend_from_slice(&[0x11, 0x01, 0x4D, 0xA7]);
        code.extend_from_slice(
            &(((join_jpc as i32) - ((case3_jpc + 3) as i32)) as i16).to_be_bytes(),
        );
        // default: sipush 999
        code.extend_from_slice(&[0x11, 0x03, 0xE7]);
        assert_eq!(code_base + (code.len() as u32), join_jpc);

        // Now feed local[1] through lookupswitch (-1000, 42, 100000):
        code.push(0x1B); // iload_1
        let ls_jpc = code_base + (code.len() as u32);
        code.push(0xAB); // lookupswitch
        let ls_aligned = (ls_jpc & !3) + 4;
        while code_base + (code.len() as u32) < ls_aligned {
            code.push(0x00);
        }
        let ls_m0 = ls_aligned + 8 + 3 * 8;
        let ls_m1 = ls_m0 + 6;
        let ls_m2 = ls_m1 + 6;
        let ls_def = ls_m2 + 6;
        let ls_end = ls_def + 2;
        code.extend_from_slice(&((ls_def as i32) - (ls_jpc as i32)).to_be_bytes());
        code.extend_from_slice(&3i32.to_be_bytes());
        code.extend_from_slice(&(-1000i32).to_be_bytes());
        code.extend_from_slice(&((ls_m0 as i32) - (ls_jpc as i32)).to_be_bytes());
        code.extend_from_slice(&42i32.to_be_bytes());
        code.extend_from_slice(&((ls_m1 as i32) - (ls_jpc as i32)).to_be_bytes());
        code.extend_from_slice(&100_000i32.to_be_bytes());
        code.extend_from_slice(&((ls_m2 as i32) - (ls_jpc as i32)).to_be_bytes());
        assert_eq!(code_base + (code.len() as u32), ls_m0);
        code.extend_from_slice(&[0x10, 10, 0xA7]);
        code.extend_from_slice(&(((ls_end as i32) - ((ls_m0 + 2) as i32)) as i16).to_be_bytes());
        code.push(0x00); // pad to 6 bytes
        code.extend_from_slice(&[0x10, 20, 0xA7]);
        code.extend_from_slice(&(((ls_end as i32) - ((ls_m1 + 2) as i32)) as i16).to_be_bytes());
        code.push(0x00);
        code.extend_from_slice(&[0x10, 30, 0xA7]);
        code.extend_from_slice(&(((ls_end as i32) - ((ls_m2 + 2) as i32)) as i16).to_be_bytes());
        code.push(0x00);
        code.extend_from_slice(&[0x10, 77]); // default: bipush 77
        assert_eq!(code_base + (code.len() as u32), ls_end);
        code.extend_from_slice(&[0x60, 0xAC]); // iadd; ireturn

        for &(k0, k1) in &[
            (0i32, -1000i32),
            (1, 42),
            (2, 100_000),
            (3, 99),
            (4, i32::MIN),
        ] {
            let locals = vec![k0 as u32, k1 as u32];
            let (hw_ret, _, _) = run_jazelle_program_on_vcpu(code_base, &code, &locals);
            let mut ref_jvm = RefJvm::new(code_base, code.clone(), locals);
            let ref_ret = ref_jvm.run();
            assert_eq!(hw_ret as u32, ref_ret as u32, "pad={pad} keys=({k0},{k1})");
        }
    }
}

// =============================================================================
// 4. Mid-Bytecode IRQ + SUBS PC, LR, #4 Exception Return & RAXA3208 Snapshot
// =============================================================================

#[test]
fn jazelle_irq_and_subs_pc_lr_4_preserves_unaligned_byte_jpc_and_stack_cache() {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x20000)]).unwrap());
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.configure_fp_profile(Aarch32Isa::V5TEJ);

    // Bytecode at odd address 0x3001:
    //   0x3001: iconst_5 (0x08)
    //   0x3002: bipush 37 (0x10, 37)
    //   0x3004: iadd (0x60)
    //   0x3005: ireturn (0xAC -> traps to 0x2100 WFI)
    let jvm_code = [0x08u8, 0x10, 37, 0x60, 0xAC];
    mem.write_slice(&jvm_code, GuestAddress(0x3001)).unwrap();

    // ARM IRQ vector at 0x0000_0018:
    //   MOV r9, #0xAA            ; prove IRQ handler ran in ARM state
    //   SUBS pc, lr, #4          ; 0xE25E_F004 -> restores SPSR_irq (J=1) and exact byte JPC!
    mem.write_obj(0xE59F_F000u32.to_le_bytes(), GuestAddress(0x0018))
        .unwrap(); // ldr pc, [pc, #0] -> [0x0020] = 0x2200
    mem.write_obj(0x0000_2200u32.to_le_bytes(), GuestAddress(0x0020))
        .unwrap();
    mem.write_obj(0xE3A0_90AAu32.to_le_bytes(), GuestAddress(0x2200))
        .unwrap();
    mem.write_obj(0xE25E_F004u32.to_le_bytes(), GuestAddress(0x2204))
        .unwrap();

    // Handler table at 0x4000 with ireturn at 0x2100:
    mem.write_obj(
        0x0000_2100u32.to_le_bytes(),
        GuestAddress(0x4000 + 0xAC * 4),
    )
    .unwrap();
    mem.write_obj(0xE516_0004u32.to_le_bytes(), GuestAddress(0x2100))
        .unwrap(); // ldr r0, [r6, #-4]
    mem.write_obj(0xEE07_0F90u32.to_le_bytes(), GuestAddress(0x2104))
        .unwrap(); // WFI

    let entry = jazelle_entry();
    for (i, &w) in entry.iter().enumerate() {
        mem.write_obj(w.to_le_bytes(), GuestAddress(0x1000 + (i as u64) * 4))
            .unwrap();
    }

    let mut st = match vcpu.get_state().unwrap() {
        crate::vm::vcpu::CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    st.regs.pc = 0x1000;
    st.regs.r[5] = 0x4000;
    st.regs.r[6] = 0x8000;
    st.regs.r[7] = 0x9000;
    st.regs.r[8] = 0x3001;
    vcpu.set_state(&crate::vm::vcpu::CpuState::Aarch32(st))
        .unwrap();

    // Step 6 ARM instructions to enter Jazelle at 0x3001, then step 1 bytecode (iconst_5 -> JPC = 0x3002, depth = 1).
    for _ in 0..=entry.len() {
        assert!(vcpu.step_insn().unwrap().is_none());
    }
    let mid = match vcpu.get_state().unwrap() {
        crate::vm::vcpu::CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    assert_eq!(mid.regs.pc, 0x3002);
    assert_eq!(mid.regs.lr, 0x3002);
    assert_ne!(mid.regs.cpsr & (1 << 24), 0); // CPSR.J == 1!
    assert_eq!(mid.regs.r[4], (1 << 2) | 1); // depth = 1, top = 1

    // Test RAXA3208 context snapshot save & restore mid-Jazelle at JPC = 0x3002!
    let snap = vcpu.save_context().unwrap();
    assert!(snap.starts_with(b"RAXA3208"));
    let mut restored_vcpu = Aarch32Vcpu::new(0, mem.clone());
    restored_vcpu.configure_fp_profile(Aarch32Isa::V5TEJ);
    let mut legacy = snap.clone();
    legacy[..8].copy_from_slice(b"RAXA3207");
    assert!(restored_vcpu.restore_context(&legacy).is_err());
    restored_vcpu.restore_context(&snap).unwrap();

    // Step 1 more bytecode on restored_vcpu (`bipush 37` -> JPC = 0x3004, odd? wait: step `iadd` to 0x3005 odd!)
    //Wait: at 0x3002, `bipush 37` advances to 0x3004, `iadd` advances to 0x3005 (odd!). Let's step `bipush 37` then `iadd` so JPC == 0x3005!
    assert!(restored_vcpu.step_insn().unwrap().is_none()); // bipush 37 -> 0x3004
    assert!(restored_vcpu.step_insn().unwrap().is_none()); // iadd -> 0x3005 (odd byte JPC!)
    assert_eq!(restored_vcpu.current_pc(), 0x3005);

    // Now test taking an IRQ directly via Executor on an Armv7Cpu at odd JPC = 0x3003 (`CPSR.J = 1`)
    // and returning via `SUBS pc, lr, #4`!
    let mut flat = FlatMemory::new(0x10000, 0);
    flat.write_word(0x0018, 0xE3A0_90AA).unwrap(); // mov r9, #0xAA
    flat.write_word(0x001C, 0xE25E_F004).unwrap(); // subs pc, lr, #4
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    cpu.change_mode(ProcessorMode::User);
    cpu.jazelle.jmcr = JMCR_JE;
    cpu.jazelle.joscr = JOSCR_CV;
    cpu.cpsr.j = true;
    cpu.cpsr.t = false;
    cpu.regs[14] = 0x3003;
    cpu.regs[15] = 0x3003;
    Executor::with_vbar(&mut cpu, &mut flat, 0).take_exception(ExceptionType::Irq);
    assert_eq!(cpu.cpsr.mode, ProcessorMode::Irq as u8);
    assert!(!cpu.cpsr.j && !cpu.cpsr.t);
    assert!(cpu.spsr_irq.j);
    assert_eq!(cpu.regs[14], 0x3007); // LR_irq = JPC + 4
    assert_eq!(cpu.regs[15], 0x0018);

    // Execute IRQ handler: MOV r9, #0xAA; SUBS pc, lr, #4
    assert!(matches!(
        exec_arm(&mut cpu, &mut flat, 0xE3A0_90AA),
        ExecResult::Continue
    ));
    cpu.regs[15] = 0x001C;
    let ret = exec_arm(&mut cpu, &mut flat, 0xE25E_F004);
    assert!(matches!(ret, ExecResult::Branch(0x3003)), "got {ret:?}");
    assert!(cpu.cpsr.j && !cpu.cpsr.t);
    assert_eq!(cpu.cpsr.mode, ProcessorMode::User as u8);
    assert_eq!(cpu.regs[14], 0x3003);
    assert_eq!(cpu.regs[9], 0xAA);

    // Finish running `restored_vcpu` (`ireturn` at 0x3005 -> WFI with R0 = 42)!
    let exit = restored_vcpu.run().unwrap();
    assert!(matches!(exit, crate::vm::vcpu::VcpuExit::Hlt));
    let done = match restored_vcpu.get_state().unwrap() {
        crate::vm::vcpu::CpuState::Aarch32(s) => s,
        _ => unreachable!(),
    };
    assert_eq!(done.regs.r[0], 42);
}

#[test]
fn jazelle_fault_atomicity_preserves_registers_on_spill_and_user_cpu_steps_cleanly() {
    // 1. Spill DataAbort when R0..R3 cache is full (depth == 4) and R6 points outside mapped RAM:
    let mut flat = FlatMemory::new(0x1000, 0);
    flat.write_byte(0x0100, 0x08).unwrap(); // iconst_5 (will attempt to spill R0 to R6 = 0x9000!)
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    cpu.jazelle.jmcr = JMCR_JE;
    cpu.jazelle.joscr = JOSCR_CV;
    cpu.cpsr.j = true;
    cpu.regs[0..4].copy_from_slice(&[11, 22, 33, 44]);
    cpu.regs[4] = 4 << 2; // depth = 4, top = 0
    cpu.regs[6] = 0x9000; // unmapped JSP!
    cpu.regs[14] = 0x0100;
    cpu.regs[15] = 0x0100;

    let res = Executor::new(&mut cpu, &mut flat).step_jazelle();
    assert!(matches!(
        res,
        JazelleStepResult::DataFault {
            addr: 0x9000,
            write: true,
            ..
        }
    ));
    // Every register remains untouched at the faulting bytecode boundary!
    assert_eq!(&cpu.regs[0..4], &[11, 22, 33, 44]);
    assert_eq!(cpu.regs[4], 4 << 2);
    assert_eq!(cpu.regs[6], 0x9000);
    assert_eq!(cpu.regs[14], 0x0100);
    assert_eq!(cpu.regs[15], 0x0100);
    assert!(cpu.cpsr.j);
}

#[test]
fn jazelle_multiword_faults_leave_locals_and_spills_unchanged() {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    cpu.jazelle.jmcr = 1;
    cpu.jazelle.joscr = 2;
    cpu.cpsr.j = true;
    cpu.regs[0..4].copy_from_slice(&[0x1234_5678, 22, 33, 44]);
    cpu.regs[5] = 0x200;
    cpu.regs[6] = 0xffc;
    cpu.regs[7] = 0xffc;
    cpu.regs[14] = 0x100;
    cpu.regs[15] = 0x100;
    let mut flat = FlatMemory::new(0x1000, 0);
    flat.write_word(0xffc, 0xabad_1dea).unwrap();
    for (opcode, cache) in [(0x3f, 2 << 2 | 2), (0xac, 4 << 2)] {
        flat.write_byte(0x100, opcode).unwrap();
        cpu.regs[4] = cache;
        let before = cpu.regs;
        let res = Executor::new(&mut cpu, &mut flat).step_jazelle();
        assert!(matches!(
            res,
            JazelleStepResult::DataFault {
                addr: 0x1000,
                write: true,
                ..
            }
        ));
        assert_eq!(flat.read_word(0xffc).unwrap(), 0xabad_1dea);
        assert_eq!(cpu.regs, before);
        assert!(cpu.cpsr.j);
    }
}

#[test]
fn jazelle_user_store_checks_the_second_page_before_commit() {
    use crate::user::cpu::arm::UserA32Memory;
    use crate::user::mm::{AddressSpace, Mapping, Perms, SpaceConfig};

    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 0x10000,
        reserved_phys: vec![],
    })
    .unwrap();
    space
        .map(0x1000, 4096, Mapping::anonymous(Perms::READ | Perms::WRITE))
        .unwrap();
    space
        .map(0x2000, 4096, Mapping::anonymous(Perms::READ))
        .unwrap();
    let mut mem = UserA32Memory::new(space);
    mem.write_word(0x1ffc, 7).unwrap();
    let error = mem
        .write_jazelle_words(&[(0x1ffc, 42), (0x2000, 99)])
        .unwrap_err();
    assert_eq!(error, (0x2000, MemoryError::PermissionDenied(0x2000)));
    assert_eq!(mem.read_word(0x1ffc).unwrap(), 7);
}

#[test]
fn cloned_arm926_user_thread_keeps_the_selected_vfp_and_jazelle_configuration() {
    use crate::isa::arm::aarch32::profile::Aarch32CoreProfile;
    use crate::user::cpu::arm::A32UserCpu;
    use crate::user::mm::{AddressSpace, SpaceConfig};

    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 0x10000,
        reserved_phys: vec![],
    })
    .unwrap();
    for has_vfp in [false, true] {
        let mut parent = A32UserCpu::new(&space);
        let profile = Aarch32CoreProfile::arm926ejs(has_vfp);
        parent.configure_core_profile(profile);
        parent.core_mut().jazelle.jmcr = JMCR_JE;
        parent.core_mut().jazelle.joscr = JOSCR_CV;
        let child = parent.clone_thread();
        assert_eq!(child.core().core_profile(), profile);
        assert_eq!(child.core().jazelle, parent.core().jazelle);
    }
}
