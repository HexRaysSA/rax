//! Shared scalar packet lowering. Every guest and temporary register is
//! materialized in a cell so aliasing and old/new views follow SMIR order.
use super::*;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::SystemOperationValidation;
use crate::ir::types::{ArchReg, HexagonReg, SrcOperand, VReg};
use OpWidth::{W8, W16, W32, W64};

mod bits;
mod decbin;
mod expression;
mod fp;
mod products;
mod saturation;
mod transfers;
mod vector;
pub(super) use decbin::CABAC_TABLE;

pub(super) fn lower(
    host: &mut impl Host,
    ops: &[SmirOp],
    profile: Profile,
    target: VReg,
) -> Option<Layout> {
    lower_in(host, ops, profile, target, Placement::default())
}

pub(super) fn lower_in(
    host: &mut impl Host,
    ops: &[SmirOp],
    profile: Profile,
    target: VReg,
    placement: Placement,
) -> Option<Layout> {
    let [first, body @ .., last] = ops else {
        return None;
    };
    if !matches!(first.kind, OpKind::HexagonPacketBegin)
        || last.kind.hexagon_clock_profile() != Some(profile)
        || ops.iter().any(|op| op.x86_hint.is_some())
    {
        return None;
    }
    let mut seen = 0;
    let mut contested = 0;
    let mut cabac = false;
    for (index, op) in body.iter().enumerate() {
        if let OpKind::HexagonSystem(operation) = op.kind
            && (!operation.valid()
                || (body.len() != 1 && !operation.valid_alu_group(ops, index + 1)))
        {
            return None;
        }
        cabac |= matches!(op.kind, OpKind::HexCabacDecBin { .. });
        // V62 introduced both the frame controls and the modern packet profile.
        if matches!(op.kind, OpKind::HexagonCheckFrame { .. }) && profile != Profile::CycleAndTimer
        {
            return None;
        }
        // One 64-bit claim cell holds disjoint R and V register sets.
        let mask = match op.kind {
            OpKind::HexagonCheckGprWrites { mask, .. } => u64::from(mask),
            OpKind::HexagonCheckVectorWrites(claim) => {
                if !claim.valid() {
                    return None;
                }
                u64::from(claim.mask) << 32
            }
            _ => continue,
        };
        if mask == 0 {
            return None;
        }
        contested |= seen & mask;
        seen |= mask;
    }
    let mut compiler = Compiler {
        host,
        defined: Vec::new(),
        high_water: 0,
        controls: Controls::default(),
        vectors: vectors::Allocator::new(placement.lines),
        transfers: transfers::Transfers::default(),
        first_temp: placement
            .temporaries
            .unwrap_or(FIRST_TEMP + if cabac { CABAC_ROWS } else { 0 }),
        contested,
    };
    let mut iter = body.iter();
    while let Some(op) = iter.next() {
        if let OpKind::Cmp {
            src1,
            ref src2,
            width,
        } = op.kind
        {
            // Consume flags as a single compare/set pair. A flag input
            // from an earlier packet or any intermediate clobber declines.
            let OpKind::SetCC {
                dst,
                cond,
                width: dest_width,
            } = iter.next()?.kind
            else {
                return None;
            };
            use Condition::*;
            if !matches!(
                cond,
                Eq | Ne | Ult | Ule | Ugt | Uge | Slt | Sle | Sgt | Sge
            ) || !matches!(width, W32 | W64)
            {
                return None;
            }
            compiler.read(A, src1)?;
            compiler.operand(B, src2)?;
            compiler.host.compare(cond, width)?;
            compiler.write(dst, dest_width)?;
        } else {
            compiler.operation(&op.kind)?;
        }
    }
    let constant_pc = if let VReg::Imm(pc) = target {
        Some(u32::try_from(pc).ok()?)
    } else {
        compiler.read(A, target)?;
        compiler.host.store(NEXT_PC, A);
        None
    };
    compiler.host.finish();
    let scalar_end = compiler
        .high_water
        .max(compiler.first_temp + compiler.defined.len());
    let (cells, vectors) = compiler.vectors.finish(scalar_end)?;
    Some(Layout {
        cells,
        vectors,
        cabac,
        controls: compiler.controls,
        transfers: compiler.transfers.finish(body)?,
        constant_pc,
    })
}

struct Compiler<'a, H> {
    host: &'a mut H,
    defined: Vec<bool>,
    first_temp: usize,
    high_water: usize,
    controls: Controls,
    vectors: vectors::Allocator,
    transfers: transfers::Transfers,
    contested: u64,
}

fn arch_cell(reg: ArchReg) -> Option<usize> {
    match reg {
        ArchReg::Hexagon(HexagonReg::R(n @ 0..=31)) => Some(usize::from(n)),
        ArchReg::Hexagon(HexagonReg::P(n @ 0..=3)) => Some(PRED + usize::from(n)),
        _ => None,
    }
}

impl<H: Host> Compiler<'_, H> {
    fn read(&mut self, reg: Reg, src: VReg) -> Option<()> {
        match src {
            VReg::Imm(value) => self.host.immediate(reg, value as u64),
            VReg::Arch(arch) => self
                .host
                .load(reg, arch_cell(arch).or_else(|| self.controls.read(arch))?),
            VReg::Virtual(id) => {
                let index = id.0 as usize;
                if !*self.defined.get(index)? {
                    return None;
                }
                self.host.load(reg, self.first_temp + index);
            }
        }
        Some(())
    }

    fn operand(&mut self, reg: Reg, src: &SrcOperand) -> Option<()> {
        match *src {
            SrcOperand::Reg(source) => self.read(reg, source),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                self.host.immediate(reg, value as u64);
                Some(())
            }
            _ => None,
        }
    }

    fn truncate(&mut self, width: OpWidth) -> Option<()> {
        match width {
            W8 | W16 => self.constant(And, width.mask()),
            W32 => self.host.copy(A, A, W32),
            W64 => {}
            _ => return None,
        }
        Some(())
    }

    fn write(&mut self, dst: VReg, width: OpWidth) -> Option<()> {
        let cell = match dst {
            VReg::Virtual(id) => {
                let index = id.0 as usize;
                if index >= MAX_CELLS - self.first_temp || self.vectors.contains(dst) {
                    return None;
                }
                if self.defined.len() <= index {
                    self.defined.resize(index + 1, false);
                }
                self.defined[index] = true;
                self.first_temp + index
            }
            VReg::Arch(arch) => arch_cell(arch).or_else(|| self.controls.write(arch))?,
            VReg::Imm(_) => return None,
        };
        if width == OpWidth::W128 {
            return None;
        }
        if (PRED..OLD_PRED).contains(&cell) {
            self.truncate(W8)?;
        } else if cell < PRED && width == W64 {
            self.truncate(W32)?;
        } else {
            self.truncate(width)?;
        }
        self.host.store(cell, A);
        Some(())
    }

    fn constant(&mut self, op: Binary, value: u64) {
        self.host.immediate(B, value);
        self.host.binary(op, W64);
    }

    /// Extract entirely in 64 bits. The two counts stay below 64 even
    /// for the sign bit at bit 63 and a one-bit field.
    fn extract(&mut self, lsb: u32, bits: u32, signed: bool) -> Option<()> {
        if bits == 0 || bits + lsb > 64 {
            return None;
        }
        if bits + lsb < 64 {
            self.constant(Shl, u64::from(64 - bits - lsb));
        }
        if bits < 64 {
            self.constant(if signed { Sar } else { Shr }, u64::from(64 - bits));
        }
        Some(())
    }

    fn binary(
        &mut self,
        op: Binary,
        dst: VReg,
        left: VReg,
        right: &SrcOperand,
        width: OpWidth,
    ) -> Option<()> {
        if !matches!(width, W32 | W64) {
            return None;
        }
        self.read(A, left)?;
        // SMIR masks Hexagon shifts to six bits, even for word results.
        // Perform these as 64-bit shifts after clearing/sign-extending the
        // word. Host word shifts would incorrectly turn 32 into zero.
        let mut machine_width = width;
        if matches!(op, Shl | Shr | Sar) && width == W32 {
            self.extract(0, 32, matches!(op, Sar))?;
            machine_width = W64;
        }
        self.operand(B, right)?;
        self.host.binary(op, machine_width);
        self.write(dst, width)
    }

    fn claim(&mut self, mask: u64, cond: Option<VReg>, sense: bool) -> Option<()> {
        let mask = mask & self.contested;
        let source = match cond {
            Some(VReg::Arch(ArchReg::Hexagon(HexagonReg::P(p @ 0..=3)))) => {
                Some(OLD_PRED + usize::from(p))
            }
            Some(VReg::Virtual(id)) if *self.defined.get(id.0 as usize)? => {
                Some(self.first_temp + id.0 as usize)
            }
            None => None,
            _ => return None,
        };
        if mask == 0 {
            return Some(());
        }
        // LL replaces a reservation and a successful SC publishes its
        // bytes immediately. No potential conflict may follow either.
        if self.transfers.locked() {
            return None;
        }
        if let Some(cell) = source {
            self.host.load(A, cell);
            self.constant(And, 1);
            // true sense selects 0 - bit, false sense selects bit - 1.
            if sense {
                self.host.copy(B, A, W64);
                self.host.immediate(A, 0);
                self.host.binary(Sub, W64);
            } else {
                self.constant(Sub, 1);
            }
            self.constant(And, mask);
        } else {
            self.host.immediate(A, mask);
        }
        self.host.copy(C, A, W64);
        self.host.load(B, CLAIMS);
        self.host.binary(And, W64);
        self.host.load(B, CONFLICT);
        self.host.binary(Or, W64);
        self.host.store(CONFLICT, A);
        self.host.copy(A, C, W64);
        self.host.load(B, CLAIMS);
        self.host.binary(Or, W64);
        self.host.store(CLAIMS, A);
        Some(())
    }

    fn operation(&mut self, op: &OpKind) -> Option<()> {
        use OpKind as K;
        match *op {
            K::HexagonSystem(operation) => {
                use rax_model_hexagon::decode::SystemOperation;
                match operation {
                    // CPU admission stages an invalidate for successful retirement.
                    SystemOperation::Invalidate(_)
                    | SystemOperation::L2Global { pages: None, .. } => Some(()),
                    SystemOperation::L2Global {
                        command,
                        pages: Some(pair),
                    } => self.global_range(command, pair),
                    SystemOperation::MemoryCopy {
                        destination,
                        source,
                        modifier,
                    } => self.copy_request(destination, source, modifier),
                    SystemOperation::Dma(op) => self.register_request(
                        op.first.unwrap_or(VReg::imm(0)),
                        op.second,
                        op.dst,
                        TransferKind::Dma(op.command),
                    ),
                    SystemOperation::Thread { command, mask } => {
                        let source = if let Some(reg) = mask {
                            let VReg::Arch(ArchReg::Hexagon(HexagonReg::R(n @ 0..=31))) = reg
                            else {
                                return None;
                            };
                            self.read(A, reg)?;
                            Some(n)
                        } else {
                            self.host.immediate(A, 1);
                            None
                        };
                        self.controls.thread = Some((command, source));
                        self.host.store(SYSTEM_OUT, A);
                        Some(())
                    }
                    SystemOperation::InvalidateAddress { base } => {
                        self.instruction_invalidate(base)
                    }
                    SystemOperation::L2Address { base, predicate } => self.register_request(
                        base,
                        None,
                        predicate,
                        TransferKind::L2Address {
                            lock: predicate.is_some(),
                        },
                    ),
                    SystemOperation::InstructionCache(op) => self.register_request(
                        op.index,
                        op.value,
                        op.dst,
                        TransferKind::InstructionIndex(op.command),
                    ),
                    SystemOperation::CacheTag(op) => self.register_request(
                        op.index,
                        op.value,
                        op.dst,
                        TransferKind::CacheTag(op.command),
                    ),
                    SystemOperation::Tlb(op) => self.tlb_request(op),
                    SystemOperation::PhysicalLoad { dst, low, high } => {
                        self.physical_load(dst, low, high)
                    }
                }
            }
            K::HexagonGuestRead { dst, index } => {
                self.host.load(A, self.controls.guest_cell(index, false)?);
                self.write(dst, W32)
            }
            K::HexagonGuestWrite { src, index } => {
                self.read(A, src)?;
                self.host.store(self.controls.guest_cell(index, true)?, A);
                Some(())
            }
            K::HexagonSupervisor(access) => {
                use crate::ir::ops::HexagonSupervisorOp::{
                    Read, ReadThread, Return, Write, WriteInterrupt, WriteThread,
                };
                match access {
                    Return { dst } => {
                        if self.controls.rte {
                            return None;
                        }
                        self.controls.rte = true;
                        self.host.load(A, RETURN_PC);
                        self.write(dst, W32)
                    }
                    Read { index, dst } => {
                        self.host.load(A, self.controls.system_cell(index, false)?);
                        self.write(dst, W32)
                    }
                    ReadThread { index, thread, dst } => {
                        self.host
                            .load(A, self.controls.peer_cell(index, thread, false)?);
                        self.write(dst, W32)
                    }
                    WriteThread { index, thread, src } => {
                        self.read(A, src)?;
                        self.host
                            .store(self.controls.peer_cell(index, thread, true)?, A);
                        Some(())
                    }
                    Write { src, .. } | WriteInterrupt { src, .. } => {
                        self.read(A, src)?;
                        self.host
                            .store(self.controls.system_cell(access.index(), true)?, A);
                        Some(())
                    }
                }
            }
            K::Lea { .. }
            | K::CheckMemoryAlignment { .. }
            | K::Load { .. }
            | K::HexagonLoadBytes { .. }
            | K::HexagonZeroLine { .. }
            | K::HexagonCheckFrame { .. }
            | K::PredLoad { .. }
            | K::Store { .. }
            | K::PredStore { .. }
            | K::LoadExclusive { .. }
            | K::StoreExclusive { .. }
            | K::AtomicStore { .. } => self.transfer(op),
            K::HexagonCheckGprWrites { mask, cond, sense } => {
                self.claim(u64::from(mask), cond, sense)
            }
            K::HexagonCheckVectorWrites(claim) => self.claim(
                u64::from(claim.mask) << 32,
                claim.condition(),
                claim.sense(),
            ),
            K::HexagonWritePacketCount { high, src } => {
                self.read(A, src)?;
                self.host.store(self.controls.write_count(high), A);
                Some(())
            }
            K::Fence {
                kind: crate::ir::types::FenceKind::ISync,
            } => {
                self.controls.isync = true;
                Some(())
            }
            K::Bswap { dst, src, width }
            | K::Rbit { dst, src, width }
            | K::Clz { dst, src, width }
            | K::Ctz { dst, src, width }
            | K::Popcnt { dst, src, width }
                if matches!(width, W32 | W64) =>
            {
                self.read(A, src)?;
                self.bit_operation(op, width)?;
                self.write(dst, width)
            }
            K::HexFp { .. }
            | K::HexFp3 { .. }
            | K::HexFpScFma { .. }
            | K::HexFpDf { .. }
            | K::HexFpRecip { .. } => self.floating(op),
            K::HexTlbMatch { dst, src1, src2 } => self.tlb_match(dst, src1, src2),
            K::HexCabacDecBin {
                dst,
                pred,
                src1,
                src2,
            } => self.decbin(dst, pred, src1, src2),
            K::ClMul { .. } | K::CmpyW128Sat { .. } => self.product(op),
            K::BidirShift {
                dst,
                ref src,
                ref amount,
                kind,
                width,
            } => {
                self.bidirectional(src, amount, kind, width, false)?;
                self.write(dst, width)
            }
            K::SatOrigShl {
                dst,
                ref src,
                ref amount,
                right,
                width: W32,
            } => {
                self.bidirectional(src, amount, u8::from(right), W32, true)?;
                self.clamp(32, true, true)?;
                self.write(dst, W32)
            }
            K::SatN {
                dst,
                ref src,
                sat_bits,
                signed,
                set_ovf,
                width,
            } if matches!(width, W32 | W64) => {
                self.operand(A, src)?;
                if width == W32 {
                    self.extract(0, 32, true)?;
                }
                self.clamp(sat_bits, signed, set_ovf)?;
                self.write(dst, width)
            }
            K::Mov {
                dst,
                ref src,
                width,
            } => {
                self.operand(A, src)?;
                self.write(dst, width)
            }
            K::Add {
                dst,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Add, dst, src1, src2, width),
            K::Sub {
                dst,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Sub, dst, src1, src2, width),
            K::And {
                dst,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            } => self.binary(And, dst, src1, src2, width),
            K::Or {
                dst,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Or, dst, src1, src2, width),
            K::Xor {
                dst,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Xor, dst, src1, src2, width),
            K::Shl {
                dst,
                src,
                ref amount,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Shl, dst, src, amount, width),
            K::Shr {
                dst,
                src,
                ref amount,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Shr, dst, src, amount, width),
            K::Sar {
                dst,
                src,
                ref amount,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Sar, dst, src, amount, width),
            K::Rol {
                dst,
                src,
                ref amount,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Rol, dst, src, amount, width),
            K::Ror {
                dst,
                src,
                ref amount,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Ror, dst, src, amount, width),
            K::MulU {
                dst_lo,
                dst_hi: Some(hi),
                src1,
                ref src2,
                width: W32,
                flags: FlagUpdate::None,
            }
            | K::MulS {
                dst_lo,
                dst_hi: Some(hi),
                src1,
                ref src2,
                width: W32,
                flags: FlagUpdate::None,
            } => {
                // Capture both sources before either (possibly aliased)
                // half of the 64-bit product is made visible.
                let signed = matches!(op, K::MulS { .. });
                self.read(A, src1)?;
                self.extract(0, 32, signed)?;
                self.host.copy(C, A, W64);
                self.operand(A, src2)?;
                self.extract(0, 32, signed)?;
                self.host.copy(B, C, W64);
                self.host.binary(Mul, W64);
                self.host.copy(C, A, W64);
                self.write(dst_lo, W32)?;
                self.host.copy(A, C, W64);
                self.constant(Shr, 32);
                self.write(hi, W32)
            }
            K::MulU {
                dst_lo,
                dst_hi: None,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            }
            | K::MulS {
                dst_lo,
                dst_hi: None,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            } => self.binary(Mul, dst_lo, src1, src2, width),
            K::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            }
            | K::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } if matches!(width, W32 | W64) => {
                self.read(A, src1)?;
                self.read(B, src2)?;
                self.host.binary(Mul, width);
                self.host.copy(B, A, W64);
                self.read(A, acc)?;
                self.host.binary(
                    if matches!(op, K::MulAdd { .. }) {
                        Add
                    } else {
                        Sub
                    },
                    width,
                );
                self.write(dst, width)
            }
            K::AndNot {
                dst,
                src1,
                ref src2,
                width,
                flags: FlagUpdate::None,
            } => {
                self.operand(A, src2)?;
                self.constant(Xor, u64::MAX);
                self.read(B, src1)?;
                self.host.binary(And, W64);
                self.write(dst, width)
            }
            K::Not { dst, src, width } => {
                self.read(A, src)?;
                self.constant(Xor, u64::MAX);
                self.write(dst, width)
            }
            K::Neg {
                dst,
                src,
                width,
                flags: FlagUpdate::None,
            } => {
                self.host.immediate(A, 0);
                self.read(B, src)?;
                self.host.binary(Sub, W64);
                self.write(dst, width)
            }
            K::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                self.read(C, cond)?;
                if dst == VReg::Arch(ArchReg::Hexagon(HexagonReg::P(3))) && src_false == dst {
                    // The loop0 drain is the last guarded P3 assignment.
                    // Preserve its write enable even when P3 was already 0xff.
                    self.host.store(P3_SELECTED, C);
                }
                self.read(A, src_true)?;
                self.read(B, src_false)?;
                self.host.select();
                self.write(dst, width)
            }
            K::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            }
            | K::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } if from_width.bits() <= to_width.bits() => {
                self.read(A, src)?;
                self.extract(0, from_width.bits(), matches!(op, K::SignExtend { .. }))?;
                self.write(dst, to_width)
            }
            K::Truncate {
                dst,
                src,
                from_width,
                to_width,
            } if from_width.bits() <= 64 && to_width.bits() <= from_width.bits() => {
                self.read(A, src)?;
                self.write(dst, to_width)
            }
            // A pair input can supply a 32-bit address from the upper half
            // of a VRMAX accumulator. op_width masks only the result.
            K::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend,
                op_width,
            } if width_bits < 64
                && u32::from(width_bits) <= op_width.bits()
                && u32::from(lsb) + u32::from(width_bits) <= 64 =>
            {
                self.read(A, src)?;
                self.extract(lsb.into(), width_bits.into(), sign_extend)?;
                self.write(dst, op_width)
            }
            K::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width,
            } if (1..64).contains(&width_bits)
                && u32::from(lsb) + u32::from(width_bits) <= op_width.bits()
                && op_width.bits() <= 64 =>
            {
                let mask = ((1u64 << width_bits) - 1) << lsb;
                self.read(A, src)?;
                self.constant(Shl, lsb.into());
                self.constant(And, mask);
                self.host.copy(C, A, W64);
                self.read(A, dst_in)?;
                self.constant(And, !mask);
                self.host.copy(B, C, W64);
                self.host.binary(Or, W64);
                self.write(dst, op_width)
            }
            K::Fence { .. } => {
                self.host.fence();
                Some(())
            }
            _ => self.vector_operation(op),
        }
    }
}
