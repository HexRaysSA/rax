//! Scalar loads and stores.

use std::iter;

use super::analysis::{Guest, guest_register};
use super::calls::Argument;
use super::integer::boxed_destination;
use super::masm::{Alu, Cc, Gpr, Masm, Shift};
use super::{Engine, unsupported};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::SmirBlock;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, MemWidth, SignExtend, VReg};
use crate::lower::LowerError;

/// Bytes cleared by `cbo.zero`.
const CACHE_BLOCK: u32 = 64;

impl<'a, M: Masm> Engine<'a, M> {
    /// Host register holding the guest virtual address. The register is either
    /// `scratch` or the pinned base register.
    pub(super) fn address(&mut self, address: &Address, scratch: Gpr) -> Result<Gpr, LowerError> {
        let (base, offset) = match address {
            Address::Direct(base) => (self.value(*base, scratch)?, 0),
            Address::BaseOffset { base, offset, .. } => {
                if let Some(base) = self.constant(*base) {
                    self.m.imm(scratch, base.wrapping_add(*offset as u64));
                    return Ok(scratch);
                }
                (self.value(*base, scratch)?, *offset)
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if !matches!(scale, 1 | 2 | 4 | 8) {
                    return unsupported(format_args!("address scale {scale}"));
                }
                let shift = scale.trailing_zeros();
                let index = self.value(*index, M::T1)?;
                match base {
                    Some(base) => {
                        let base = self.value(*base, scratch)?;
                        if shift == 0 {
                            self.m.alu(Alu::Add, true, scratch, base, index);
                        } else {
                            self.m.add_shifted(scratch, base, index, shift);
                        }
                    }
                    None => self.m.shift_imm(Shift::Shl, true, scratch, index, shift),
                }
                (scratch, i64::from(*disp))
            }
            Address::Absolute(value) => {
                self.m.imm(scratch, *value);
                (scratch, 0)
            }
            Address::PcRel { offset, base, .. } => {
                let value = base.unwrap_or(0).wrapping_add(*offset as u64);
                self.m.imm(scratch, value);
                (scratch, 0)
            }
            other => return unsupported(format_args!("address {other:?}")),
        };
        if offset == 0 {
            return Ok(base);
        }
        self.m.alu_imm(Alu::Add, true, scratch, base, offset);
        Ok(scratch)
    }

    fn scalar_size(width: MemWidth) -> Result<u32, LowerError> {
        match width {
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 | MemWidth::B8 => Ok(width.bytes()),
            other => unsupported(format_args!("scalar access width {other:?}")),
        }
    }

    /// Pinned floating-point register that the next operation fills with the
    /// boxed binary32 value loaded at `position`.
    fn boxed_load(
        &self,
        block: &SmirBlock,
        position: usize,
        dst: VReg,
        width: MemWidth,
    ) -> Option<usize> {
        if width != MemWidth::B4 || !self.dies_at(dst, position + 1) {
            return None;
        }
        let OpKind::Or {
            dst: boxed,
            src1,
            src2,
            width,
            ..
        } = &block.ops.get(position + 1)?.kind
        else {
            return None;
        };
        let n = boxed_destination(*boxed, src2, *width)?;
        (*src1 == dst && self.regions.float_pins[n].is_some()).then_some(n)
    }

    pub(super) fn lower_load(
        &mut self,
        block: &'a SmirBlock,
        position: usize,
        dst: VReg,
        address: &'a Address,
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<(), LowerError> {
        let size = Self::scalar_size(width)?;
        let signed = sign == SignExtend::Sign;
        let boxed = self.boxed_load(block, position, dst, width);
        let float = match guest_register(dst) {
            Some(Guest::Float(n)) if size == 8 && self.regions.float_pins[n].is_some() => Some(n),
            _ => boxed,
        };
        let stream = self.page_stream(position);
        if let Some(n) = float {
            let alone = move |e: &mut Self| e.load_float(n, address, size, stream);
            match self.shared_address(position, address, alone)? {
                Some(shared) => {
                    if let Some(host) = self.regions.float_pins[n] {
                        self.m.fload(host, shared.base, shared.offset, size);
                    }
                    self.m.bind(shared.done);
                }
                None => alone(self)?,
            }
            let single = boxed.is_some();
            self.note_float(n, single, single);
            if single {
                self.skip = Some(position + 1);
            }
            return Ok(());
        }

        let expected = self.expected_distance(iter::once(position), address);
        let alone =
            move |e: &mut Self| e.load_integer(dst, address, size, signed, stream, expected);
        let Some(shared) = self.shared_address(position, address, alone)? else {
            return alone(self);
        };
        let target = self.target(dst, M::T0);
        self.m
            .load(target, shared.base, shared.offset, size, signed);
        self.define(dst, target)?;
        self.m.bind(shared.done);
        Ok(())
    }

    /// Load with a translation of its own, or with that of `stream`. The state has
    /// an expected distance at `expected`.
    fn load_integer(
        &mut self,
        dst: VReg,
        address: &'a Address,
        size: u32,
        signed: bool,
        stream: Option<usize>,
        expected: Option<i32>,
    ) -> Result<(), LowerError> {
        let va = self.address(address, M::T0)?;
        let target = self.target(dst, M::T0);
        if let Some(stream) = stream {
            let addend = self.page_addend(stream, M::T1);
            self.m.load_indexed(target, va, addend, size, signed);
            return self.define(dst, target);
        }
        let done = self.m.new_label();
        if self.options.fast_tlb {
            let miss = self.cold(move |e| {
                e.call_load(va, size, signed)?;
                e.m.mov(target, M::T0);
                e.m.jump(done);
                Ok(())
            });
            let table = self.tlb_table(false, M::T1);
            let mut addend = self.m.probe_tlb(table, va, size, miss);
            if let Some(slot) = expected {
                addend = self.expect_distance(slot, addend);
            }
            self.m.load_indexed(target, va, addend, size, signed);
        } else {
            self.call_load(va, size, signed)?;
            self.m.mov(target, M::T0);
        }
        self.m.bind(done);
        self.define(dst, target)
    }

    fn load_float(
        &mut self,
        n: usize,
        address: &'a Address,
        size: u32,
        stream: Option<usize>,
    ) -> Result<(), LowerError> {
        let Some(host) = self.regions.float_pins[n] else {
            return unsupported("load to an unassigned floating-point register");
        };
        let va = self.address(address, M::T0)?;
        if let Some(stream) = stream {
            let addend = self.page_addend(stream, M::T1);
            self.m.fload_indexed(host, va, addend, size);
            return Ok(());
        }
        let done = self.m.new_label();
        if self.options.fast_tlb {
            let miss = self.cold(move |e| {
                e.call_load(va, size, false)?;
                e.m.fmov_from_gpr(size == 8, host, M::T0);
                e.m.jump(done);
                Ok(())
            });
            let table = self.tlb_table(false, M::T1);
            let addend = self.m.probe_tlb(table, va, size, miss);
            self.m.fload_indexed(host, va, addend, size);
        } else {
            self.call_load(va, size, false)?;
            self.m.fmov_from_gpr(size == 8, host, M::T0);
        }
        self.m.bind(done);
        Ok(())
    }

    /// Load through the runtime. The extended value is in `T0`.
    fn call_load(&mut self, address: Gpr, size: u32, signed: bool) -> Result<(), LowerError> {
        let retired = self.retirement(M::T1);
        self.call(
            Regs::LOAD_FN_OFFSET,
            &[
                Argument::Context,
                Argument::Register(address),
                Argument::Immediate(u64::from(size)),
                Argument::Immediate(u64::from(signed)),
                Argument::Register(retired),
                Argument::Immediate(self.state.pc),
            ],
        )?;
        self.trap_unless_one(M::T1)
    }

    pub(super) fn lower_store(
        &mut self,
        position: usize,
        src: VReg,
        address: &'a Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if width == MemWidth::B64 && src == VReg::Imm(0) {
            return self.lower_clear_block(address);
        }
        let size = Self::scalar_size(width)?;
        let stream = self.page_stream(position);
        if let Some(Guest::Float(n)) = guest_register(src)
            && let Some(host) = self.regions.float_pins[n]
        {
            if size == 8 {
                self.box_singles(self.state.unboxed & (1 << n));
            }
            let alone = move |e: &mut Self| {
                let va = e.address(address, M::T0)?;
                if let Some(stream) = stream {
                    let addend = e.page_addend(stream, M::T2);
                    e.m.fstore_indexed(host, va, addend, size);
                    return Ok(());
                }
                e.store_float(host, va, size)
            };
            let Some(shared) = self.shared_address(position, address, alone)? else {
                return alone(self);
            };
            self.m.fstore(host, shared.base, shared.offset, size);
            self.m.bind(shared.done);
            return Ok(());
        }

        let alone = move |e: &mut Self| e.store_integer(src, address, size, stream);
        let Some(shared) = self.shared_address(position, address, alone)? else {
            return alone(self);
        };
        let value = self.low_value(src, M::T2)?;
        self.m.store(value, shared.base, shared.offset, size);
        self.m.bind(shared.done);
        Ok(())
    }

    /// Store with a translation of its own, or with that of `stream`.
    fn store_integer(
        &mut self,
        src: VReg,
        address: &'a Address,
        size: u32,
        stream: Option<usize>,
    ) -> Result<(), LowerError> {
        let va = self.address(address, M::T0)?;
        let value = self.low_value(src, M::T2)?;
        if let Some(stream) = stream {
            let addend = self.page_addend(stream, M::T1);
            self.m.store_indexed(value, va, addend, size);
            return Ok(());
        }
        if !self.options.fast_tlb {
            return self.call_store(va, value, size);
        }
        let done = self.m.new_label();
        let miss = self.cold(move |e| {
            e.call_store(va, value, size)?;
            e.m.jump(done);
            Ok(())
        });
        let table = self.tlb_table(true, M::T1);
        let addend = self.m.probe_tlb(table, va, size, miss);
        self.m.store_indexed(value, va, addend, size);
        self.m.bind(done);
        Ok(())
    }

    fn store_float(&mut self, host: u8, va: Gpr, size: u32) -> Result<(), LowerError> {
        if !self.options.fast_tlb {
            self.m.fmov_to_gpr(true, M::T2, host);
            return self.call_store(va, M::T2, size);
        }
        let done = self.m.new_label();
        let miss = self.cold(move |e| {
            e.m.fmov_to_gpr(true, M::T2, host);
            e.call_store(va, M::T2, size)?;
            e.m.jump(done);
            Ok(())
        });
        let table = self.tlb_table(true, M::T1);
        let addend = self.m.probe_tlb(table, va, size, miss);
        self.m.fstore_indexed(host, va, addend, size);
        self.m.bind(done);
        Ok(())
    }

    /// Store the low `size` bytes of `value` through the runtime.
    fn call_store(&mut self, address: Gpr, value: Gpr, size: u32) -> Result<(), LowerError> {
        let mut value = value;
        if size < 8 {
            self.m.extend(M::T2, value, 8 * size, false);
            value = M::T2;
        }
        let retired = self.retirement(M::T1);
        self.call(
            Regs::STORE_FN_OFFSET,
            &[
                Argument::Context,
                Argument::Register(address),
                Argument::Register(value),
                Argument::Immediate(u64::from(size)),
                Argument::Register(retired),
                Argument::Immediate(self.state.pc),
            ],
        )?;
        self.trap_unless_one(M::T0)?;
        self.refresh_budget();
        Ok(())
    }

    /// `cbo.zero`: clear the aligned 64-byte block that contains the address.
    fn lower_clear_block(&mut self, address: &'a Address) -> Result<(), LowerError> {
        let va = self.address(address, M::T0)?;
        let done = self.m.new_label();
        if self.options.fast_tlb {
            let miss = self.cold(move |e| {
                e.call_clear_block(va)?;
                e.m.jump(done);
                Ok(())
            });
            let block = !i64::from(CACHE_BLOCK - 1);
            self.m.alu_imm(Alu::And, true, M::T2, va, block);
            let table = self.tlb_table(true, M::T1);
            let addend = self.m.probe_tlb(table, M::T2, CACHE_BLOCK, miss);
            self.m.alu(Alu::Add, true, M::T1, M::T2, addend);
            self.m.vzero(M::V0);
            for offset in (0..CACHE_BLOCK as i32).step_by(16) {
                self.m.fstore(M::V0, M::T1, offset, 16);
            }
        } else {
            self.call_clear_block(va)?;
        }
        self.m.bind(done);
        Ok(())
    }

    fn call_clear_block(&mut self, address: Gpr) -> Result<(), LowerError> {
        let pc = self.state.pc;
        let trap = self.cold(move |e| e.emit_exit(pc, Regs::EXIT_TRAP));
        self.m
            .load(M::T1, M::STATE, Regs::CBO_ZERO_FN_OFFSET, 8, false);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, trap);
        self.call(
            Regs::CBO_ZERO_FN_OFFSET,
            &[Argument::Context, Argument::Register(address)],
        )?;
        self.trap_unless_one(M::T0)?;
        self.refresh_budget();
        Ok(())
    }
}
