//! Decoded scalar, control-flow, and vector instruction execution.

mod copy;
mod destinations;
mod predicates;
pub mod semantics;

pub(crate) use destinations::{PacketClaims, destinations};
pub(crate) use predicates::Forwarding;

use crate::cpu::{BranchTarget, HexagonVcpu, MmioPending};
use crate::decode::frames::{FRAME_OVERFLOW, has_frame_registers};
use crate::decode::{
    AddrMode, CmpKind, CombineOperand, DecodedInsn, ExtendKind, MemOpKind, MemOpSrc, MemSign,
    MemWidth, PredCond, ShiftKind, SpliceAmount, VLoadMode, check_opcode,
};
use crate::memory::vec_to_bytes;
use crate::opcode::{DecodedOp, Opcode};
use rax_contracts::VcpuExit;
use rax_core::error::MemoryAccessKind::{Read, Write};
use rax_core::error::{Error, Result};
use rax_core::guest::Endianness;
use semantics::{SemCtx, dispatch, merge_predicate};

/// 32-bit register-amount shift (`asl`/`asr`/`lsr`(Rs,Rt)).
///
/// The shift amount is the low 7 bits of `rt` sign-extended to a signed value
/// in `[-64, 63]` (`fSXTN(7,32,RtV)`); a negative amount reverses the shift
/// direction (`fBIDIR_*` macros). The shift is evaluated in 64 bits then
/// truncated, so amounts up to 63 are well defined and saturate to all-zero or
/// all-sign as the spec requires.
fn hex_reg_shift32(val: u32, rt: u32, kind: ShiftKind) -> u32 {
    let raw = rt & 0x7f;
    let shamt = ((raw as i32) << 25) >> 25; // sign-extend bit 6
    let result: i64 = match kind {
        // asl: signed source, left-biased (negative amount -> arithmetic right).
        ShiftKind::Lsl => {
            let s = val as i32 as i64;
            if shamt < 0 {
                (s >> ((-shamt) - 1)) >> 1
            } else {
                s << shamt
            }
        }
        // asr: signed source, right-biased (negative amount -> left).
        ShiftKind::Asr => {
            let s = val as i32 as i64;
            if shamt < 0 {
                (s << ((-shamt) - 1)) << 1
            } else {
                s >> shamt
            }
        }
        // lsr: unsigned source, right-biased (negative amount -> logical left).
        ShiftKind::Lsr => {
            let u = val as u64;
            (if shamt < 0 {
                (u << ((-shamt) - 1)) << 1
            } else {
                u >> shamt
            }) as i64
        }
    };
    result as u32
}

impl HexagonVcpu {
    pub(crate) fn eval_pred(&self, cond: PredCond, new_p: &[Option<u8>; 4]) -> bool {
        let val = if cond.pred_new {
            new_p[cond.pred as usize].unwrap_or(self.old_regs().p[cond.pred as usize])
        } else {
            self.old_regs().p[cond.pred as usize]
        };
        // Conditional execution tests only the least-significant bit.
        let lsb = val & 1 != 0;
        if cond.sense { lsb } else { !lsb }
    }

    fn read_reg_with_new(&self, reg: u8, new_r: &[Option<u32>; 32]) -> u32 {
        new_r[reg as usize].unwrap_or(self.regs.r[reg as usize])
    }

    // The pair is validated before taking any branch. In encoded order the
    // first taken jump wins, including its call/link side effect (V68 §8.7).
    fn set_branch(&self, branch: &mut Option<BranchTarget>, target: u32, is_call: bool) {
        branch.get_or_insert(BranchTarget { target, is_call });
    }

    fn semantic_inputs<'a>(
        &'a self,
        immext: Option<u32>,
        new_r: &'a mut [Option<u32>; 32],
        new_p: &'a mut [Option<u8>; 4],
    ) -> SemCtx<'a> {
        SemCtx {
            isa: self._isa,
            regs: self.effects.initial.as_deref().unwrap_or(&self.regs),
            new_r: &mut *new_r,
            new_p: &mut *new_p,
            vnew: &self.new_v,
            vtmp: &self.new_v_tmp,
            v_writes: Vec::new(),
            q_writes: Vec::new(),
            invalid_hvx_access: std::cell::Cell::new(false),
            immext,
            usr_or: 0,
        }
    }

    /// Execute an admitted generated opcode with its original operand fields.
    /// Returns `Ok(true)` if a handler ran, `Ok(false)` if the opcode is not yet
    /// modelled there (caller treats it as a genuine decode failure).
    fn try_sem(
        &mut self,
        dop: &DecodedOp,
        immext: Option<u32>,
        new_r: &mut [Option<u32>; 32],
        new_p: &mut [Option<u8>; 4],
    ) -> Result<bool> {
        check_opcode(dop, self._isa)
            .map_err(|why| Error::Emulator(format!("Hexagon {why} on {:?}", self._isa)))?;
        let mut floating_point = false;
        let (usr_or, v_writes, q_writes) = {
            let mut ctx = self.semantic_inputs(immext, new_r, new_p);
            if !dispatch(dop, &mut ctx, &mut floating_point) {
                if ctx.invalid_hvx_access() {
                    return Err(Error::Emulator(format!(
                        "invalid HVX register operand for {:?}",
                        dop.opcode
                    )));
                }
                return Ok(false);
            }
            (ctx.usr_or, ctx.v_writes, ctx.q_writes)
        };
        if dop.opcode == Opcode::Y2_icinva {
            let Some(rs) = dop.field(b's') else {
                return Ok(false);
            };
            let address = self.old_regs().r[rs.value as usize];
            self.effects.cache = self.instruction_invalidation(address)?;
        }
        self.effects.floating_point |= floating_point;
        self.effects.isync |= dop.opcode == Opcode::Y2_isync;
        if let Some((i, _)) = v_writes
            .iter()
            .find(|(i, _)| (*i as usize) >= self.new_v.len())
        {
            return Err(Error::Emulator(format!(
                "invalid HVX vector register write V{i}"
            )));
        }
        if let Some((i, _)) = q_writes
            .iter()
            .find(|(i, _)| (*i as usize) >= self.new_q.len())
        {
            return Err(Error::Emulator(format!(
                "invalid HVX predicate register write Q{i}"
            )));
        }
        for (i, val) in v_writes {
            self.new_v[i as usize] = Some(val);
        }
        for (i, val) in q_writes {
            self.new_q[i as usize] = Some(val);
        }
        if usr_or != 0 {
            self.regs.c[8] |= usr_or;
        }
        Ok(true)
    }

    /// V69 p.254 uses one read for the complete byte sequence. The first
    /// addressed byte occupies lane zero even in the compatibility BE mode.
    pub(crate) fn read_unpack_bytes(&self, logical: u64, count: u32) -> Result<u32> {
        let mut bytes = [0; 4];
        match count {
            2 => self.read_packet_data(logical, &mut bytes[..2])?,
            4 => self.read_packet_data(logical, &mut bytes)?,
            _ => return Err(Error::Emulator("invalid Hexagon unpack width".into())),
        }
        Ok(u32::from_le_bytes(bytes))
    }

    /// V69 §7.3.2. Allocation and deallocation use the same XOR on
    /// the saved link only. Control-register writes in this packet retire later.
    fn frame_link(&self, link: u32) -> u32 {
        if has_frame_registers(self._isa) {
            link ^ self.old_regs().c[17]
        } else {
            link
        }
    }

    /// Probe both permissions before the read and retain the resolved
    /// address through writeback. The serial/debug apertures cannot serve
    /// an indivisible packet's read and write as separate device exits.
    pub(crate) fn memop_address(&self, address: u32, width: MemWidth) -> Result<u64> {
        let ea = self.modify_address(address, Some(width))?;
        if Self::is_mmio(ea) {
            return Err(Error::Emulator(
                "hexagon memop on MMIO address not supported".to_string(),
            ));
        }
        Ok(ea)
    }

    pub(crate) fn execute_insn(
        &mut self,
        insn: DecodedInsn,
        packet_pc: u32,
        immext: Option<u32>,
        prior_r: &[Option<u32>; 32],
        new_r: &mut [Option<u32>; 32],
        new_p: &mut [Option<u8>; 4],
        branch: &mut Option<BranchTarget>,
    ) -> Result<Option<VcpuExit>> {
        match insn {
            DecodedInsn::ImmExt { .. } => {
                return Err(Error::Emulator("unexpected immext in execute".to_string()));
            }
            DecodedInsn::Add { dst, src1, src2 } => {
                let val = self.regs.r[src1 as usize].wrapping_add(self.regs.r[src2 as usize]);
                new_r[dst as usize] = Some(val);
            }
            DecodedInsn::Sub { dst, src1, src2 } => {
                let val = self.regs.r[src1 as usize].wrapping_sub(self.regs.r[src2 as usize]);
                new_r[dst as usize] = Some(val);
            }
            DecodedInsn::And { dst, src1, src2 } => {
                new_r[dst as usize] = Some(self.regs.r[src1 as usize] & self.regs.r[src2 as usize]);
            }
            DecodedInsn::AndImm { dst, src, imm } => {
                new_r[dst as usize] = Some(self.regs.r[src as usize] & imm);
            }
            DecodedInsn::OrImm { dst, src, imm } => {
                new_r[dst as usize] = Some(self.regs.r[src as usize] | imm);
            }
            DecodedInsn::Or { dst, src1, src2 } => {
                new_r[dst as usize] = Some(self.regs.r[src1 as usize] | self.regs.r[src2 as usize]);
            }
            DecodedInsn::Xor { dst, src1, src2 } => {
                new_r[dst as usize] = Some(self.regs.r[src1 as usize] ^ self.regs.r[src2 as usize]);
            }
            DecodedInsn::AddImm { dst, src, imm } => {
                let val = self.regs.r[src as usize].wrapping_add(imm as u32);
                new_r[dst as usize] = Some(val);
            }
            // SubImmRev: Rd = #s - Rs (reversed subtract)
            DecodedInsn::SubImmRev { dst, src, imm } => {
                let val = (imm as u32).wrapping_sub(self.regs.r[src as usize]);
                new_r[dst as usize] = Some(val);
            }
            DecodedInsn::Mov { dst, src } => {
                new_r[dst as usize] = Some(self.regs.r[src as usize]);
            }
            DecodedInsn::MovImm { dst, imm } => {
                new_r[dst as usize] = Some(imm as u32);
            }
            DecodedInsn::ClearCond { dst, pred } => {
                if self.eval_pred(pred, new_p) {
                    new_r[dst as usize] = Some(0);
                }
            }
            DecodedInsn::Extend { dst, src, kind } => {
                let val = self.regs.r[src as usize];
                let result = match kind {
                    ExtendKind::Sxt8 => (val as i8 as i32) as u32,
                    ExtendKind::Sxt16 => (val as i16 as i32) as u32,
                    ExtendKind::Zxt8 => (val & 0xff) as u32,
                    ExtendKind::Zxt16 => (val & 0xffff) as u32,
                };
                new_r[dst as usize] = Some(result);
            }
            DecodedInsn::Combine { dst, high, low } => {
                let odd = dst.wrapping_add(1);
                if odd >= 32 {
                    return Err(Error::Emulator(
                        "invalid register pair for combine".to_string(),
                    ));
                }
                let low_val = match low {
                    CombineOperand::Reg(reg) => self.regs.r[reg as usize],
                    CombineOperand::Imm(val) => val,
                };
                let high_val = match high {
                    CombineOperand::Reg(reg) => self.regs.r[reg as usize],
                    CombineOperand::Imm(val) => val,
                };
                new_r[dst as usize] = Some(low_val);
                new_r[odd as usize] = Some(high_val);
            }
            DecodedInsn::Load {
                dst,
                addr,
                width,
                sign,
                pred,
            } => {
                if let Some(cond) = pred {
                    if !self.eval_pred(cond, new_p) {
                        return Ok(None);
                    }
                }

                let (addr, update) = self.resolve_addr(addr);

                if let Some((reg, value)) = update {
                    new_r[reg as usize] = Some(value);
                }

                let addr = self.scalar_address(addr, Read, width)?;
                if Self::is_mmio(addr) {
                    let size = match width {
                        MemWidth::Byte => 1,
                        MemWidth::Half => 2,
                        MemWidth::Word => 4,
                        MemWidth::Double => {
                            return Err(Error::Emulator(
                                "doubleword mmio load not supported".to_string(),
                            ));
                        }
                    };
                    let signed = matches!(sign, MemSign::Signed) && size < 4;
                    self.pending_mmio = Some(MmioPending {
                        addr: addr as u32,
                        dst,
                        size,
                        signed,
                    });
                    return Ok(Some(VcpuExit::MmioRead { addr, size }));
                }

                if width == MemWidth::Double {
                    let even = dst & !1;
                    let odd = even.wrapping_add(1);
                    if odd >= 32 {
                        return Err(Error::Emulator(
                            "invalid register pair for doubleword load".to_string(),
                        ));
                    }
                    let val = self.read_u64(addr)?;
                    new_r[even as usize] = Some(val as u32);
                    new_r[odd as usize] = Some((val >> 32) as u32);
                } else {
                    let val = self.load_mem(addr, width, sign)?;
                    new_r[dst as usize] = Some(val);
                }
            }
            DecodedInsn::LoadAlign {
                dst_pair,
                addr,
                width,
                pred,
            } => {
                // Predicate CANCEL: no Ryy write and no post-increment.
                if let Some(cond) = pred {
                    if !self.eval_pred(cond, new_p) {
                        return Ok(None);
                    }
                }
                let (addr, update) = self.resolve_addr(addr);
                if let Some((reg, value)) = update {
                    new_r[reg as usize] = Some(value);
                }
                let even = dst_pair & !1;
                let odd = even.wrapping_add(1);
                if odd >= 32 {
                    return Err(Error::Emulator(
                        "invalid register pair for loadalign".to_string(),
                    ));
                }
                // The FIFO shift reads the packet-entry pair. An overlapping
                // address update has already raised the duplicate-write fault.
                let lo = u64::from(self.regs.r[even as usize]);
                let hi = u64::from(self.regs.r[odd as usize]);
                let old = lo | (hi << 32);
                // `w` = access width in bits (8 byte / 16 half). Shift Ryy right
                // by w and insert the freshly-loaded value at the top:
                //   Ryy = (Ryy u>> w) | (zxt(load) << (64-w)).
                let addr = self.logical_address(addr, Read)?;
                let (w, loaded) = match width {
                    MemWidth::Byte => (8u32, self.read_u8(addr)? as u64),
                    MemWidth::Half => (16u32, self.read_u16(addr)? as u64),
                    _ => {
                        return Err(Error::Emulator(
                            "loadalign supports only byte/half".to_string(),
                        ));
                    }
                };
                let result = (old >> w) | (loaded << (64 - w));
                new_r[even as usize] = Some(result as u32);
                new_r[odd as usize] = Some((result >> 32) as u32);
            }
            DecodedInsn::LoadUnpack {
                dst,
                addr,
                count,
                sign,
                pred,
            } => {
                // Predicate CANCEL (none of the bsw/bzw forms are predicated
                // today, but honour the field for forward-compatibility).
                if let Some(cond) = pred {
                    if !self.eval_pred(cond, new_p) {
                        return Ok(None);
                    }
                }
                let (addr, update) = self.resolve_addr(addr);
                if let Some((reg, value)) = update {
                    new_r[reg as usize] = Some(value);
                }
                // Load `count` contiguous bytes; unpack each into a halfword
                // lane, sign- (membh) or zero-extended (memubh).
                let addr = self.logical_address(addr, Read)?;
                let packed = self.read_unpack_bytes(addr, u32::from(count))?;
                let mut result: u64 = 0;
                for i in 0..u32::from(count) {
                    let b = (packed >> (8 * i)) as u8;
                    let lane = match sign {
                        MemSign::Signed => (b as i8 as i16) as u16,
                        MemSign::Unsigned => b as u16,
                    };
                    result |= (lane as u64) << (16 * i);
                }
                if count == 2 {
                    new_r[dst as usize] = Some(result as u32);
                } else {
                    let even = dst & !1;
                    let odd = even.wrapping_add(1);
                    if odd >= 32 {
                        return Err(Error::Emulator(
                            "invalid register pair for loadunpack".to_string(),
                        ));
                    }
                    new_r[even as usize] = Some(result as u32);
                    new_r[odd as usize] = Some((result >> 32) as u32);
                }
            }
            DecodedInsn::Store {
                src,
                addr,
                width,
                pred,
                src_new,
                high_half,
            } => {
                if let Some(cond) = pred {
                    if !self.eval_pred(cond, new_p) {
                        // Cancelled store: no memory write AND no post-increment.
                        return Ok(None);
                    }
                }

                let (addr, update) = self.resolve_addr(addr);

                if let Some((reg, value)) = update {
                    new_r[reg as usize] = Some(value);
                }

                let addr = self.scalar_address(addr, Write, width)?;
                if width == MemWidth::Double {
                    let even = src & !1;
                    let odd = even.wrapping_add(1);
                    if odd >= 32 {
                        return Err(Error::Emulator(
                            "invalid register pair for doubleword store".to_string(),
                        ));
                    }
                    if Self::is_mmio(addr) {
                        return Err(Error::Emulator(
                            "doubleword mmio store not supported".to_string(),
                        ));
                    }
                    let even_val = if src_new {
                        self.read_reg_with_new(even, prior_r)
                    } else {
                        self.regs.r[even as usize]
                    };
                    let odd_val = if src_new {
                        self.read_reg_with_new(odd, prior_r)
                    } else {
                        self.regs.r[odd as usize]
                    };
                    let combined = ((odd_val as u64) << 32) | even_val as u64;
                    self.write_u64(addr, combined)?;
                } else {
                    let mut val = if src_new {
                        self.read_reg_with_new(src, prior_r)
                    } else {
                        self.regs.r[src as usize]
                    };
                    // `storerf` high-half store: the stored halfword is Rt[31:16].
                    if high_half {
                        val >>= 16;
                    }

                    if Self::is_mmio(addr) {
                        let data = match width {
                            MemWidth::Byte => vec![val as u8],
                            MemWidth::Half => match self.endian {
                                Endianness::Little => (val as u16).to_le_bytes().to_vec(),
                                Endianness::Big => (val as u16).to_be_bytes().to_vec(),
                            },
                            MemWidth::Word => match self.endian {
                                Endianness::Little => val.to_le_bytes().to_vec(),
                                Endianness::Big => val.to_be_bytes().to_vec(),
                            },
                            MemWidth::Double => {
                                return Err(Error::Emulator(
                                    "doubleword mmio store not supported".to_string(),
                                ));
                            }
                        };
                        return Ok(Some(VcpuExit::MmioWrite { addr, data }));
                    }
                    self.store_mem(addr, width, val)?;
                }
            }
            DecodedInsn::StoreImm {
                value,
                addr,
                width,
                pred,
            } => {
                if let Some(cond) = pred {
                    if !self.eval_pred(cond, new_p) {
                        return Ok(None);
                    }
                }
                let addr = match addr {
                    AddrMode::Offset { base, offset } => {
                        let base_val = self.regs.r[base as usize];
                        base_val.wrapping_add(offset as u32)
                    }
                    AddrMode::GpOffset { offset } => {
                        let gp = self.old_regs().control(11);
                        gp.wrapping_add(offset as u32)
                    }
                    AddrMode::Abs { addr } => addr,
                    AddrMode::RegScaled { base, index, shift } => {
                        let base_val = self.regs.r[base as usize];
                        let idx = self.regs.r[index as usize].wrapping_shl(shift as u32);
                        base_val.wrapping_add(idx)
                    }
                    AddrMode::PostIncImm { .. }
                    | AddrMode::PostIncReg { .. }
                    | AddrMode::PostIncBrev { .. }
                    | AddrMode::PostIncCircImm { .. }
                    | AddrMode::PostIncCircReg { .. }
                    | AddrMode::AbsSet { .. }
                    | AddrMode::IndexAbs { .. } => {
                        return Err(Error::Emulator(
                            "post-increment store immediate not supported".to_string(),
                        ));
                    }
                };

                let addr = self.scalar_address(addr, Write, width)?;
                if Self::is_mmio(addr) {
                    let data = match width {
                        MemWidth::Byte => vec![value as u8],
                        MemWidth::Half => match self.endian {
                            Endianness::Little => (value as u16).to_le_bytes().to_vec(),
                            Endianness::Big => (value as u16).to_be_bytes().to_vec(),
                        },
                        MemWidth::Word => match self.endian {
                            Endianness::Little => value.to_le_bytes().to_vec(),
                            Endianness::Big => value.to_be_bytes().to_vec(),
                        },
                        MemWidth::Double => {
                            return Err(Error::Emulator(
                                "doubleword mmio store immediate not supported".to_string(),
                            ));
                        }
                    };
                    return Ok(Some(VcpuExit::MmioWrite { addr, data }));
                }
                self.store_mem(addr, width, value)?;
            }
            DecodedInsn::AllocFrame { base, size } => {
                let sp = self.regs.r[base as usize];
                let ea = sp.wrapping_sub(8);
                let fp = self.regs.r[30];
                let lr = self.frame_link(self.regs.r[31]);
                let value = ((lr as u64) << 32) | fp as u64;
                self.write_u64(self.logical_address(ea, Write)?, value)?;
                let new_sp = ea.wrapping_sub(size);
                // V68 p.329 checks after the doubleword access. An
                // overflow cancels that staged write and the entire packet.
                if has_frame_registers(self._isa) && new_sp < self.old_regs().c[16] {
                    return Ok(Some(VcpuExit::Exception(FRAME_OVERFLOW)));
                }
                new_r[base as usize] = Some(new_sp);
                new_r[30] = Some(ea);
            }
            DecodedInsn::DeallocFrame {
                base,
                dst,
                update_lr_fp,
            } => {
                let addr = self.regs.r[base as usize];
                let value = self.read_u64(self.logical_address(addr, Read)?)?;
                let fp = (value & 0xffff_ffff) as u32;
                let lr = self.frame_link((value >> 32) as u32);
                if let Some(dst) = dst {
                    let idx = dst as usize;
                    if idx < 32 {
                        new_r[idx] = Some(fp);
                    }
                    if idx + 1 < 32 {
                        new_r[idx + 1] = Some(lr);
                    }
                }
                if update_lr_fp {
                    new_r[30] = Some(fp);
                    new_r[31] = Some(lr);
                }
                new_r[29] = Some(addr.wrapping_add(8));
            }
            DecodedInsn::DeallocReturn {
                base,
                dst,
                pred,
                update_lr_fp,
            } => {
                if let Some(cond) = pred {
                    if !self.eval_pred(cond, new_p) {
                        return Ok(None);
                    }
                }
                let addr = self.regs.r[base as usize];
                let value = self.read_u64(self.logical_address(addr, Read)?)?;
                let fp = (value & 0xffff_ffff) as u32;
                let lr = self.frame_link((value >> 32) as u32);
                if let Some(dst) = dst {
                    let idx = dst as usize;
                    if idx < 32 {
                        new_r[idx] = Some(fp);
                    }
                    if idx + 1 < 32 {
                        new_r[idx + 1] = Some(lr);
                    }
                }
                if update_lr_fp {
                    new_r[30] = Some(fp);
                    new_r[31] = Some(lr);
                }
                new_r[29] = Some(addr.wrapping_add(8));
                self.set_branch(branch, lr & !0x3, false);
            }
            DecodedInsn::Jump { offset } => {
                let target = packet_pc.wrapping_add(offset as u32) & !0x3;
                self.set_branch(branch, target, false);
            }
            DecodedInsn::JumpCond {
                offset,
                pred,
                sense,
                pred_new,
            } => {
                let cond = PredCond {
                    pred,
                    sense,
                    pred_new,
                };
                if self.eval_pred(cond, new_p) {
                    let target = packet_pc.wrapping_add(offset as u32) & !0x3;
                    self.set_branch(branch, target, false);
                }
            }
            DecodedInsn::JumpReg { src } => {
                let target = self.regs.r[src as usize] & !0x3;
                self.set_branch(branch, target, false);
            }
            DecodedInsn::JumpRegCond {
                src,
                pred,
                sense,
                pred_new,
            } => {
                let cond = PredCond {
                    pred,
                    sense,
                    pred_new,
                };
                if self.eval_pred(cond, new_p) {
                    let target = self.regs.r[src as usize] & !0x3;
                    self.set_branch(branch, target, false);
                }
            }
            DecodedInsn::JumpRegZero { src, kind, offset } => {
                // `if (cmp.<kind>(Rs,#0)) jump #r13:2`: a DIRECT PC-relative jump
                // conditioned on a register compare-to-zero.
                let a = self.regs.r[src as usize] as i32;
                let take = match kind {
                    CmpKind::Eq => a == 0,
                    CmpKind::Ne => a != 0,
                    CmpKind::Gte => a >= 0,
                    CmpKind::Lte => a <= 0,
                    _ => false,
                };
                if take {
                    let target = packet_pc.wrapping_add(offset as u32) & !0x3;
                    self.set_branch(branch, target, false);
                }
            }
            DecodedInsn::JumpSet { dst, value, offset } => {
                let val = match value {
                    crate::decode::JumpSetSrc::Reg(reg) => self.regs.r[reg as usize],
                    crate::decode::JumpSetSrc::Imm(imm) => imm,
                };
                new_r[dst as usize] = Some(val);
                let target = packet_pc.wrapping_add(offset as u32) & !0x3;
                self.set_branch(branch, target, false);
            }
            DecodedInsn::Nop | DecodedInsn::HintJumpReg { .. } => {}
            DecodedInsn::Rte => {
                *branch = Some(BranchTarget {
                    target: self.hardware().expect("admitted RTE").read(3),
                    is_call: false,
                })
            }
            DecodedInsn::Breakpoint => self.effects.breakpoint = self.isdb_enabled(),
            DecodedInsn::Trace(trace) => self.effects.trace = Some(trace),
            DecodedInsn::CompoundCmpJump {
                kind,
                src1,
                src2,
                write_pred,
                sense,
                new_value,
                offset,
            } => {
                use crate::decode::CmpJumpKind;
                // Resolution preserves the read mode: ordinary compares read
                // packet-old inputs; only `_jumpnv` reads an in-flight GPR.
                let a = if new_value {
                    self.read_reg_with_new(src1, prior_r)
                } else {
                    self.regs.r[src1 as usize]
                };
                let result = match kind {
                    CmpJumpKind::Eq => a == self.regs.r[src2 as usize],
                    CmpJumpKind::Gt => (a as i32) > (self.regs.r[src2 as usize] as i32),
                    CmpJumpKind::Gtu => a > self.regs.r[src2 as usize],
                    CmpJumpKind::Lt => (a as i32) < (self.regs.r[src2 as usize] as i32),
                    CmpJumpKind::Ltu => a < self.regs.r[src2 as usize],
                    CmpJumpKind::EqImm(imm) => (a as i32) == imm,
                    CmpJumpKind::GtImm(imm) => (a as i32) > imm,
                    CmpJumpKind::GtuImm(imm) => a > imm,
                    CmpJumpKind::EqN1 => (a as i32) == -1,
                    CmpJumpKind::GtN1 => (a as i32) > -1,
                    CmpJumpKind::TstBit0 => a & 1 != 0,
                };
                // The predicate-writing (`_jump`) forms write P0/P1 with the
                // compare result; the `_jumpnv` forms write no predicate.
                let branch_result = if let Some(p) = write_pred {
                    merge_predicate(new_p, p, if result { 0xff } else { 0 });
                    new_p[p as usize].is_some_and(|value| value & 1 != 0)
                } else {
                    result
                };
                // Predicate-writing forms consume the aggregate P0/P1.new;
                // new-value register comparisons branch on their own result.
                if branch_result == sense {
                    let target = packet_pc.wrapping_add(offset as u32) & !0x3;
                    self.set_branch(branch, target, false);
                }
            }
            DecodedInsn::Call { offset, pred } => {
                let take = pred.map_or(true, |cond| self.eval_pred(cond, new_p));
                if take {
                    let target = packet_pc.wrapping_add(offset as u32) & !0x3;
                    self.set_branch(branch, target, true);
                }
            }
            DecodedInsn::CallReg { src, pred } => {
                let take = pred.map_or(true, |cond| self.eval_pred(cond, new_p));
                if take {
                    let target = self.regs.r[src as usize] & !0x3;
                    self.set_branch(branch, target, true);
                }
            }
            DecodedInsn::Cmp {
                pred,
                src1,
                src2,
                kind,
            } => {
                let a = self.regs.r[src1 as usize];
                let b = self.regs.r[src2 as usize];
                let result = match kind {
                    CmpKind::Eq => a == b,
                    CmpKind::Gt => (a as i32) > (b as i32),
                    CmpKind::Gtu => a > b,
                    CmpKind::Ne => a != b,
                    CmpKind::Lte => (a as i32) <= (b as i32),
                    CmpKind::Lteu => a <= b,
                    CmpKind::Gte => (a as i32) >= (b as i32),
                };
                merge_predicate(new_p, pred, if result { 0xff } else { 0 });
            }
            DecodedInsn::CmpImm {
                pred,
                src,
                imm,
                kind,
                unsigned,
            } => {
                let a = self.regs.r[src as usize];
                let result = if unsigned {
                    let b = imm as u32;
                    match kind {
                        CmpKind::Eq => a == b,
                        CmpKind::Gt => (a as i32) > (b as i32),
                        CmpKind::Gtu => a > b,
                        CmpKind::Ne => a != b,
                        CmpKind::Lte => (a as i32) <= (b as i32),
                        CmpKind::Lteu => a <= b,
                        CmpKind::Gte => (a as i32) >= (b as i32),
                    }
                } else {
                    let b = imm as i32;
                    match kind {
                        CmpKind::Eq => (a as i32) == b,
                        CmpKind::Gt => (a as i32) > b,
                        CmpKind::Gtu => a > b as u32,
                        CmpKind::Ne => (a as i32) != b,
                        CmpKind::Lte => (a as i32) <= b,
                        CmpKind::Lteu => a <= b as u32,
                        CmpKind::Gte => (a as i32) >= b,
                    }
                };
                merge_predicate(new_p, pred, if result { 0xff } else { 0 });
            }
            DecodedInsn::Mul { dst, src1, src2 } => {
                let val = self.regs.r[src1 as usize].wrapping_mul(self.regs.r[src2 as usize]);
                new_r[dst as usize] = Some(val);
            }
            DecodedInsn::ShiftImm {
                dst,
                src,
                kind,
                amount,
            } => {
                let val = self.regs.r[src as usize];
                let shamt = (amount & 0x1f) as u32;
                let result = match kind {
                    ShiftKind::Lsl => val.wrapping_shl(shamt),
                    ShiftKind::Lsr => val.wrapping_shr(shamt),
                    ShiftKind::Asr => ((val as i32) >> shamt) as u32,
                };
                new_r[dst as usize] = Some(result);
            }
            DecodedInsn::ShiftReg {
                dst,
                src,
                amt,
                kind,
            } => {
                let val = self.regs.r[src as usize];
                let rt = self.regs.r[amt as usize];
                new_r[dst as usize] = Some(hex_reg_shift32(val, rt, kind));
            }
            DecodedInsn::System(op) => self.system_result(op, new_r, new_p)?,
            DecodedInsn::SupervisorTransfer(access) => self.supervisor_result(access, new_r)?,
            DecodedInsn::GuestTransfer(access) => {
                self.guest_transfer(access, new_r);
            }
            DecodedInsn::TfrCrR { dst, src } => {
                new_r[dst as usize] = Some(self.read_packet_control(src as usize));
            }
            DecodedInsn::TfrRrCr { dst, src } => {
                let val = self.regs.r[src as usize];
                self.write_packet_control(dst as usize, val, new_p);
            }
            DecodedInsn::TfrCrRPair { dst, src } => {
                // Rdd = Css: read the even/odd control-register pair into a GPR pair.
                new_r[dst as usize] = Some(self.read_packet_control(src as usize));
                new_r[dst as usize + 1] = Some(self.read_packet_control(src as usize + 1));
            }
            DecodedInsn::TfrRrCrPair { dst, src } => {
                // Cdd = Rss: write a GPR pair into the control-register pair.
                let lo = self.regs.r[src as usize];
                let hi = self.regs.r[src as usize + 1];
                self.write_packet_control(dst as usize, lo, new_p);
                self.write_packet_control(dst as usize + 1, hi, new_p);
            }
            DecodedInsn::DcZero { base } => {
                self.zero_cache_line(packet_pc, self.regs.r[base as usize])?;
            }
            DecodedInsn::LoopStartReg {
                loop_id,
                start_offset,
                count_reg,
                lpcfg,
            } => {
                let count = self.regs.r[count_reg as usize];
                let sa = packet_pc.wrapping_add(start_offset as u32) & !0x3;
                if loop_id == 0 {
                    self.regs.c[0] = sa;
                    self.regs.c[1] = count;
                } else {
                    self.regs.c[2] = sa;
                    self.regs.c[3] = count;
                }
                if loop_id == 0 {
                    self.set_lpcfg(u32::from(lpcfg.unwrap_or(0)));
                    if lpcfg.is_some() {
                        new_p[3] = Some(0);
                    }
                }
            }
            DecodedInsn::LoopStartImm {
                loop_id,
                start_offset,
                count,
                lpcfg,
            } => {
                let sa = packet_pc.wrapping_add(start_offset as u32) & !0x3;
                if loop_id == 0 {
                    self.regs.c[0] = sa;
                    self.regs.c[1] = count;
                } else {
                    self.regs.c[2] = sa;
                    self.regs.c[3] = count;
                }
                if loop_id == 0 {
                    self.set_lpcfg(u32::from(lpcfg.unwrap_or(0)));
                    if lpcfg.is_some() {
                        new_p[3] = Some(0);
                    }
                }
            }
            DecodedInsn::Trap1 { reg, imm } => {
                return self.virtual_instruction(Some(reg), imm, packet_pc, new_r, branch);
            }
            DecodedInsn::Trap0 { imm } => {
                return self.virtual_instruction(None, imm, packet_pc, new_r, branch);
            }
            // Read-modify-write memory op: mem[Rs+#off] OP= (Rt | #imm | bit).
            DecodedInsn::MemOp {
                base,
                offset,
                width,
                op,
                src,
            } => {
                let ea = self.regs.r[base as usize].wrapping_add(offset as u32);
                let ea = self.memop_address(ea, width)?;
                let cur = self.load_mem(ea, width, MemSign::Unsigned)?;
                let srcval = match src {
                    MemOpSrc::Reg(reg) => self.regs.r[reg as usize],
                    MemOpSrc::Imm(value) => value,
                };
                let result = match op {
                    MemOpKind::Add => cur.wrapping_add(srcval),
                    MemOpKind::Sub => cur.wrapping_sub(srcval),
                    MemOpKind::And => cur & srcval,
                    MemOpKind::Or => cur | srcval,
                    MemOpKind::ClrBit => cur & !(1u32 << (srcval & 0x1f)),
                    MemOpKind::SetBit => cur | (1u32 << (srcval & 0x1f)),
                };
                self.store_mem(ea, width, result)?;
            }
            // Packet preflight already installed the temporary inputs.
            DecodedInsn::VTemp { .. } => {}
            // HVX vector load: Vd = vmem(base + offset) (buffered to new_v).
            DecodedInsn::VLoad {
                dst,
                base,
                offset,
                post_inc,
                post_inc_mod,
                aligned,
                mode,
                pred,
            } => {
                // Scalar-predicated load: CANCEL (no register write, no
                // post-increment) when the predicate is false.
                let do_load = match pred {
                    Some(cond) => self.eval_pred(cond, new_p),
                    None => true,
                };
                if do_load {
                    let mut ea = self.regs.r[base as usize].wrapping_add(offset as u32);
                    if aligned {
                        ea &= !127;
                    }
                    // Current and temporary loads were read at admission.
                    // A second read here could observe a concurrent writer.
                    if mode != VLoadMode::Temporary {
                        let vec = if mode == VLoadMode::Current {
                            self.new_v_tmp[dst as usize].ok_or_else(|| {
                                Error::Emulator(
                                    "Hexagon current vector load lost its packet input".into(),
                                )
                            })?
                        } else {
                            self.read_vec(ea)?
                        };
                        self.new_v[dst as usize] = Some(vec);
                    }
                    // Post-increment: `pi` by the (vector-unit) immediate, `ppu` by
                    // the modifier register Mu (full byte value).
                    let inc = post_inc
                        .map(|i| i as u32)
                        .or_else(|| post_inc_mod.map(|m| self.modifier(m)));
                    if let Some(inc) = inc {
                        new_r[base as usize] = Some(self.regs.r[base as usize].wrapping_add(inc));
                    }
                }
            }
            // HVX vector store: vmem(base + offset) = Vs.
            DecodedInsn::VStore {
                src,
                base,
                offset,
                post_inc,
                post_inc_mod,
                aligned,
                pred,
                qmask,
                new_value,
                srls,
            } => {
                // Scalar-predicated store: CANCEL (no write, no post-increment)
                // when the predicate is false. A byte-masked (qmask) store always
                // executes; it only masks which bytes change.
                let do_store = match pred {
                    Some(cond) => self.eval_pred(cond, new_p),
                    None => true,
                };
                if do_store {
                    let mut ea = self.regs.r[base as usize].wrapping_add(offset as u32);
                    if aligned {
                        ea &= !127;
                    }
                    // Scatter release is a barrier with no vector source.
                    let bytes = if srls {
                        None
                    } else if new_value {
                        if let Some(p) = self.vector_store_source {
                            let value = self.new_v[p as usize].as_ref().ok_or_else(|| {
                                Error::Emulator("missing selected HVX .new value".into())
                            })?;
                            Some(vec_to_bytes(value))
                        } else {
                            let (data, valid) = self.gather_tmp.as_ref().ok_or_else(|| {
                                Error::Emulator("missing selected HVX gather value".into())
                            })?;
                            let mut enable = 0u128;
                            for (i, &valid) in valid.iter().enumerate() {
                                enable |= u128::from(valid) << i;
                            }
                            self.write_vector(ea, data, Some(enable), true)?;
                            None
                        }
                    } else {
                        let i = src as usize;
                        Some(vec_to_bytes(
                            self.new_v_tmp[i].as_ref().unwrap_or(&self.regs.v[i]),
                        ))
                    };
                    if let Some(bytes) = bytes {
                        let mask = qmask.map(|(q, sense)| {
                            let bits = self.regs.q[q as usize]
                                .iter()
                                .rev()
                                .fold(0u128, |bits, &word| (bits << 32) | u128::from(word));
                            if sense { bits } else { !bits }
                        });
                        self.write_vector(ea, &bytes, mask, false)?;
                    }
                    // Post-increment: `pi` by the (vector-unit) immediate, `ppu` by
                    // the modifier register Mu. The `srls` scatter-release barrier
                    // is a pure ordering hint and does NOT write back the base, so
                    // its `_pi`/`_ppu` forms perform no post-increment (matching
                    // qemu-hexagon).
                    let inc = if srls {
                        None
                    } else {
                        post_inc
                            .map(|i| i as u32)
                            .or_else(|| post_inc_mod.map(|m| self.modifier(m)))
                    };
                    if let Some(inc) = inc {
                        new_r[base as usize] = Some(self.regs.r[base as usize].wrapping_add(inc));
                    }
                }
            }
            DecodedInsn::VScatter { .. } | DecodedInsn::VGather { .. } => {
                return self.indexed_memory(insn);
            }
            // Absolute value: Rd = |Rs|, with optional saturation
            DecodedInsn::Abs { dst, src, sat } => {
                let val = self.regs.r[src as usize] as i32;
                let result = if sat {
                    // Saturating absolute value
                    // Special case: 0x80000000 saturates to 0x7fffffff
                    if val == i32::MIN {
                        // Set overflow flag in USR (C8)
                        self.regs.c[8] |= 1; // OVF bit
                        i32::MAX as u32
                    } else {
                        val.abs() as u32
                    }
                } else {
                    // Non-saturating: wraps on MIN_VALUE
                    val.wrapping_abs() as u32
                };
                new_r[dst as usize] = Some(result);
            }
            // Saturating negation: Rd = sat(-Rs)
            DecodedInsn::NegSat { dst, src } => {
                let val = self.regs.r[src as usize] as i32;
                // Special case: -0x80000000 saturates to 0x7fffffff
                let result = if val == i32::MIN {
                    // Set overflow flag in USR (C8)
                    self.regs.c[8] |= 1; // OVF bit
                    i32::MAX as u32
                } else {
                    (-val) as u32
                };
                new_r[dst as usize] = Some(result);
            }
            // Signed maximum: Rd = max(Rs, Rt)
            DecodedInsn::Max { dst, src1, src2 } => {
                let a = self.regs.r[src1 as usize] as i32;
                let b = self.regs.r[src2 as usize] as i32;
                let result = if a > b { a } else { b };
                new_r[dst as usize] = Some(result as u32);
            }
            // Unsigned maximum: Rd = maxu(Rs, Rt)
            DecodedInsn::Maxu { dst, src1, src2 } => {
                let a = self.regs.r[src1 as usize];
                let b = self.regs.r[src2 as usize];
                let result = if a > b { a } else { b };
                new_r[dst as usize] = Some(result);
            }
            // Signed minimum: Rd = min(Rs, Rt)
            DecodedInsn::Min { dst, src1, src2 } => {
                let a = self.regs.r[src1 as usize] as i32;
                let b = self.regs.r[src2 as usize] as i32;
                let result = if a < b { a } else { b };
                new_r[dst as usize] = Some(result as u32);
            }
            // Unsigned minimum: Rd = minu(Rs, Rt)
            DecodedInsn::Minu { dst, src1, src2 } => {
                let a = self.regs.r[src1 as usize];
                let b = self.regs.r[src2 as usize];
                let result = if a < b { a } else { b };
                new_r[dst as usize] = Some(result);
            }
            DecodedInsn::StoreNew { .. } => {
                // New-value stores are resolved to a regular Store by the packet
                // driver before reaching here; seeing one is a logic error.
                return Err(Error::Emulator("unresolved new-value store".to_string()));
            }
            DecodedInsn::LoadLocked { dst, base, width } => {
                self.load_locked(self.regs.r[base as usize], width, dst, new_r)?;
            }
            DecodedInsn::StoreCond {
                src,
                base,
                width,
                success_pred,
            } => {
                let addr = self.regs.r[base as usize];
                if let Some(pd) = success_pred {
                    let success = self.store_conditional(addr, width, src)?;
                    new_p[usize::from(pd)] = Some(if success { 0xff } else { 0 });
                } else if width == MemWidth::Double {
                    // A release store is unconditional and goes through the
                    // same tracked packet publication as any ordinary store.
                    let pair = usize::from(src & !1);
                    let value =
                        u64::from(self.regs.r[pair]) | (u64::from(self.regs.r[pair + 1]) << 32);
                    self.write_u64(self.logical_address(addr, Write)?, value)?;
                } else {
                    self.store_mem(
                        self.logical_address(addr, Write)?,
                        width,
                        self.regs.r[usize::from(src)],
                    )?;
                }
            }
            DecodedInsn::Vsplice {
                dst,
                src_low,
                src_high,
                amount,
            } => {
                // Rdd = Rtt << N*8 | zxt(N*8)(Rss): low N bytes from Rss, high
                // (8-N) bytes from Rtt. N is #u3 or Pu&7 (range 0..=7, so the
                // shift is always < 64 and well-defined).
                let n = match amount {
                    SpliceAmount::Imm(v) => (v & 0x7) as u32,
                    SpliceAmount::Pred(p) => (self.regs.p[p as usize] & 0x7) as u32,
                };
                let bits = n * 8;
                let rss_even = src_low & !1;
                let rss_odd = rss_even.wrapping_add(1);
                let rtt_even = src_high & !1;
                let rtt_odd = rtt_even.wrapping_add(1);
                let rss = ((self.regs.r[rss_odd as usize] as u64) << 32)
                    | self.regs.r[rss_even as usize] as u64;
                let rtt = ((self.regs.r[rtt_odd as usize] as u64) << 32)
                    | self.regs.r[rtt_even as usize] as u64;
                let low_mask = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
                let result = (rtt << bits) | (rss & low_mask);
                let even = dst & !1;
                let odd = even.wrapping_add(1);
                new_r[even as usize] = Some(result as u32);
                new_r[odd as usize] = Some((result >> 32) as u32);
            }
            DecodedInsn::Generated(op) => {
                if !self.try_sem(&op, immext, new_r, new_p)? {
                    return Err(self.invalid_packet(
                        packet_pc,
                        format!("unsupported Hexagon opcode {:?}", op.opcode),
                    ));
                }
            }
            DecodedInsn::Unknown(word) => {
                return Err(self.invalid_packet(
                    packet_pc,
                    format!("unknown hexagon instruction 0x{word:08x}"),
                ));
            }
        }

        Ok(None)
    }
}
