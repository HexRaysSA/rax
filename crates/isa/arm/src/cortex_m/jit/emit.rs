//! Building blocks of the SMIR translation: registers, temporaries, blocks,
//! and the lazily evaluated condition flags.
//!
//! Guest registers live in the AArch64 register file of the native code:
//!
//! | Register | Contents |
//! |----------|----------|
//! | X0-X12 | R0-R12, zero-extended |
//! | X13 | the current stack pointer, a multiple of 4 |
//! | X14 | LR |
//! | X15 | xPSR.Q, GE and IPSR, in their xPSR positions |
//! | X16, X17, X19-X25 | temporaries of one instruction |
//! | X18 | PRIMASK, FAULTMASK, CONTROL, BASEPRI and the event register ([`special`]) |
//! | X26 | the value an LDREX loaded whose reservation is deferred |
//! | X27 | [`Carry::Register`] |
//! | X28 | the other stack pointer |
//! | X29 | the result N and Z are taken from after its register changed |
//! | X30 | a value used by the next operation only |
//! | NZCV | the condition flags that are not lazy |
//!
//! Instructions that need more temporaries, which are long register lists, get
//! virtual registers.

use std::collections::{BTreeMap, HashMap, HashSet};

use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    ArchReg, ArmReg, BlockId, Condition, OpId, OpWidth, ShiftOp, SrcOperand, VReg,
};
use rax_smir::ir::{SmirBlock, Terminator};

use super::KeyMap;
use super::exclusive::Reserved;
use super::exit::{Carry, ExitInfo, InstructionKey, Place, Result32};
use super::kind::{Features, Kind};
use super::plan::{Loc, Mode, Plan, condition_flags, flag};

pub(super) const SP: u8 = 13;
pub(super) const LR: u8 = 14;
/// Q, GE and IPSR.
pub(super) const STATUS: u8 = 15;
pub(super) const SPECIAL: u8 = 18;
/// The value at the memory of a deferred reservation, zero-extended.
pub(super) const EXPECTED: u8 = 26;
const CARRY: u8 = 27;
pub(super) const OTHER_SP: u8 = 28;
const RESULT: u8 = 29;
const SCRATCH: u8 = 30;
const TEMPS: [u8; 9] = [16, 17, 19, 20, 21, 22, 23, 24, 25];
/// Register numbers from here on are those of virtual registers.
const FIRST_VIRTUAL: u8 = 32;
/// The first virtual register that is not a temporary.
const CONDITIONS: u32 = 32;

/// The fields of X18.
pub(super) mod special {
    pub const PRIMASK: u8 = 0;
    pub const FAULTMASK: u8 = 1;
    pub const BASEPRI: u8 = 8;
    pub const CONTROL: u8 = 16;
    pub const EVENT: u8 = 24;
    /// NMI or HardFault is active, so that FAULTMASK cannot be set.
    pub const NEGATIVE_PRIORITY: u8 = 25;
    /// The exclusive monitor may hold a reservation.
    pub const RESERVED: u8 = 26;
}

/// The condition flags in bits [31:28]. The optimizer knows that an access to
/// this register reads or writes the flags.
const NZCV: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));

/// The second operand of an operation.
pub(super) fn src(n: u8) -> SrcOperand {
    SrcOperand::Reg(x(n))
}

pub(super) fn shifted(n: u8, shift: ShiftOp, amount: u8) -> SrcOperand {
    SrcOperand::Shifted {
        reg: x(n),
        shift,
        amount,
    }
}

pub(super) fn imm(value: u32) -> SrcOperand {
    SrcOperand::Imm(i64::from(value))
}

pub(super) fn x(n: u8) -> VReg {
    match n.checked_sub(FIRST_VIRTUAL) {
        Some(index) => VReg::virt(index.into()),
        None => VReg::Arch(ArchReg::Arm(ArmReg::X(n))),
    }
}

pub(super) const W32: OpWidth = OpWidth::W32;
pub(super) const W64: OpWidth = OpWidth::W64;
const NO_FLAGS: FlagUpdate = FlagUpdate::None;

pub(super) struct Emitter<'a> {
    pub plan: &'a Plan,
    pub mode: Mode,
    pub features: Features,
    /// The index the region will have.
    region: usize,
    /// The instruction being translated.
    pub loc: Loc,
    /// Its number in the order of translation.
    number: u32,
    /// The flags observed after it.
    pub live: u8,
    /// The flags before it that it or its exits observe, or that it keeps for
    /// later instructions.
    pub live_in: u8,
    pub nz: Result32,
    pub carry: Carry,
    /// Instructions of the current block not yet in the retirement counter.
    pub uncounted: i64,
    block: SmirBlock,
    /// The instruction the current block begins with.
    block_start: InstructionKey,
    temps_used: usize,
    next_block: u32,
    next_virtual: u32,
    pub blocks: Vec<SmirBlock>,
    pub block_ids: BTreeMap<Loc, BlockId>,
    /// Blocks that leave the region, by the guest PC they report.
    exit_blocks: BTreeMap<u64, BlockId>,
    /// The state at the exits in the middle of blocks, by the PC they report.
    pub exits: KeyMap<ExitInfo>,
    /// The edges where native code checks the instruction limit, with the PC
    /// it reports when it leaves the region there.
    pub limit_checks: HashMap<(BlockId, BlockId), u64>,
    /// The blocks that end with an ISB. The checks behind them look for requests
    /// of other processors.
    pub request_checks: HashSet<BlockId>,
    pub counts: HashMap<BlockId, u64>,
    /// The edges that make a reservation, whose blocks are not translated yet.
    pub reserving_edges: Vec<ReservingEdge>,
}

/// An edge between two instructions on which a deferred reservation is made.
pub(super) struct ReservingEdge {
    /// The block on the edge.
    pub block: BlockId,
    pub from: Loc,
    pub to: Loc,
    pub reserved: Reserved,
}

impl<'a> Emitter<'a> {
    /// An emitter for `plan`, which will be the region with index `region`.
    pub fn new(plan: &'a Plan, mode: Mode, features: Features, region: usize) -> Self {
        let block_ids: BTreeMap<Loc, BlockId> = plan
            .starts
            .iter()
            .enumerate()
            .map(|(index, &loc)| (loc, BlockId(index as u32)))
            .collect();
        let next_block = block_ids.len() as u32;
        Emitter {
            plan,
            mode,
            features,
            region,
            loc: plan.entry,
            number: 0,
            live: 0,
            live_in: 0,
            nz: Result32::Host,
            carry: Carry::Host,
            uncounted: 0,
            block: SmirBlock::new(BlockId(u32::MAX), 0),
            block_start: InstructionKey::new(region, 0),
            temps_used: 0,
            next_block,
            next_virtual: CONDITIONS,
            blocks: Vec::new(),
            block_ids,
            exit_blocks: BTreeMap::new(),
            exits: KeyMap::default(),
            limit_checks: HashMap::new(),
            request_checks: HashSet::new(),
            counts: HashMap::new(),
            reserving_edges: Vec::new(),
        }
    }

    /// Moves on to the instruction at `loc`.
    pub fn next_instruction(&mut self, loc: Loc) {
        self.loc = loc;
        self.number += 1;
    }

    /// The guest PC of the operations of the current instruction.
    fn key(&self) -> InstructionKey {
        InstructionKey::new(self.region, self.number)
    }

    // ------------------------------------------------------------------
    // Blocks
    // ------------------------------------------------------------------

    pub fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.next_block);
        self.next_block += 1;
        id
    }

    /// Starts the block `id` at the current instruction, with the current flag
    /// locations and count.
    pub fn begin(&mut self, id: BlockId) {
        self.block_start = self.key();
        self.block = SmirBlock::new(id, self.block_start.refused());
    }

    /// Assumes what holds where control enters a block of the plan: the live
    /// flags are in NZCV and all earlier instructions are counted.
    pub fn enter_block(&mut self) {
        self.nz = Result32::Host;
        self.carry = Carry::Host;
        self.uncounted = 0;
    }

    /// Ends the current block without counting its instructions; the
    /// successor continues with the same `uncounted`.
    pub fn end_uncounted(&mut self, terminator: Terminator) {
        let mut block = std::mem::replace(&mut self.block, SmirBlock::new(BlockId(u32::MAX), 0));
        block.set_terminator(terminator);
        self.blocks.push(block);
    }

    /// Ends the current block and counts its instructions.
    pub fn end(&mut self, terminator: Terminator) {
        debug_assert!(self.uncounted >= 0);
        if self.uncounted > 0 {
            self.counts.insert(self.block.id, self.uncounted as u64);
        }
        self.uncounted = 0;
        self.end_uncounted(terminator);
    }

    /// The block that leaves the region reporting `key`.
    pub fn exit_block(&mut self, key: u64) -> BlockId {
        if let Some(&id) = self.exit_blocks.get(&key) {
            return id;
        }
        let id = self.new_block();
        self.exit_blocks.insert(key, id);
        id
    }

    /// The block for control reaching `target` from the current block, which
    /// must be the one that branches there.
    pub fn edge(&mut self, target: Loc) -> BlockId {
        let Some(reserved) = self.plan.deferrals.between(self.loc, target) else {
            return self.direct_edge(target);
        };
        let block = self.new_block();
        self.reserving_edges.push(ReservingEdge {
            block,
            from: self.loc,
            to: target,
            reserved,
        });
        block
    }

    /// As [`Self::edge`], without the reservation to make on the way.
    pub fn direct_edge(&mut self, target: Loc) -> BlockId {
        let Some(&id) = self.block_ids.get(&target) else {
            return self.exit_block(target.key());
        };
        if self.plan.checks_limit(self.loc, target) {
            return self.limited_edge(target);
        }
        id
    }

    /// The block at `target`, which is in the region, for a branch of the
    /// current block that checks the instruction limit.
    pub fn limited_edge(&mut self, target: Loc) -> BlockId {
        let id = self.block_ids[&target];
        self.limit_checks.insert((self.block.id, id), target.key());
        id
    }

    /// Lets the current block, which an ISB ends, look for requests at its end.
    pub fn check_requests(&mut self) {
        self.request_checks.insert(self.block.id);
    }

    /// The exit blocks with the guest PCs they report, and those of them at
    /// which no other region can continue.
    pub fn take_exits(&mut self) -> (HashMap<BlockId, u64>, HashSet<BlockId>) {
        let exits = std::mem::take(&mut self.exit_blocks);
        let mut native = HashMap::with_capacity(exits.len());
        let mut returning = HashSet::new();
        for (key, id) in exits {
            let mut block = SmirBlock::new(id, key);
            block.set_terminator(Terminator::Return { values: Vec::new() });
            self.blocks.push(block);
            native.insert(id, key);
            if !matches!(Place::from_pc(key), Place::After { ended: false, .. }) {
                returning.insert(id);
            }
        }
        (native, returning)
    }

    /// Ends the current block and the region in front of the current
    /// instruction, which the runtime has to execute.
    pub fn replay(&mut self) {
        let target = self.replay_block();
        self.end_uncounted(Terminator::Branch { target });
    }

    /// Leaves the region for the runtime to execute the current
    /// instruction unless `condition` is nonzero.
    pub fn replay_unless(&mut self, condition: u8) {
        let exit = self.replay_block();
        let continue_block = self.new_block();
        self.end_uncounted(Terminator::CondBranch {
            cond: x(condition),
            true_target: continue_block,
            false_target: exit,
        });
        self.begin(continue_block);
    }

    fn replay_block(&mut self) -> BlockId {
        let pc = self.key().replay();
        self.note_exit(pc, self.uncounted);
        self.exit_block(pc)
    }

    /// Notes the state that a refused access of the current instruction finds.
    /// Native code then counts the instructions of the block before this one.
    pub fn record_exit(&mut self) {
        let key = self.key();
        let uncounted = self.uncounted - key.since(self.block_start);
        self.note_exit(key.refused(), uncounted);
    }

    fn note_exit(&mut self, pc: u64, uncounted: i64) {
        let decoded = self.plan.insns[&self.loc].decoded;
        let info = ExitInfo {
            loc: self.loc,
            uncounted,
            nz: self.nz,
            carry: self.carry,
            decoded,
            is_unpredictable_unaligned: matches!(decoded.kind, Kind::LoadPc { .. }),
        };
        let previous = self.exits.insert(pc, info);
        debug_assert!(
            previous.is_none_or(|previous| previous == info),
            "{:?} has the exit states {previous:?} and {info:?}",
            self.plan.insns[&self.loc]
        );
    }

    // ------------------------------------------------------------------
    // Operations
    // ------------------------------------------------------------------

    pub fn op(&mut self, kind: OpKind) {
        let id = OpId(self.block.ops.len() as u16);
        self.block
            .push_op(SmirOp::new(id, self.key().refused(), kind));
    }

    /// Releases the temporaries of the previous instruction.
    pub fn reset_temps(&mut self) {
        self.temps_used = 0;
    }

    pub fn temp(&mut self) -> u8 {
        let index = self.temps_used;
        self.temps_used += 1;
        TEMPS.get(index).copied().unwrap_or_else(|| {
            let index = index - TEMPS.len();
            debug_assert!(index < CONDITIONS as usize);
            FIRST_VIRTUAL + index as u8
        })
    }

    /// Releases all temporaries of this instruction but the first one.
    pub fn keep_first_temp(&mut self) {
        self.temps_used = 1;
    }

    /// A slower temporary for a value that is used at once.
    pub fn result_scratch(&self) -> u8 {
        SCRATCH
    }

    /// `d = value`, 32 bits.
    pub fn mov(&mut self, d: u8, value: SrcOperand) {
        self.op(OpKind::Mov {
            dst: x(d),
            src: value,
            width: W32,
        });
    }

    pub fn constant(&mut self, d: u8, value: u32) {
        self.mov(d, imm(value));
    }

    pub fn add(&mut self, d: u8, n: u8, value: SrcOperand, width: OpWidth) {
        self.op(OpKind::Add {
            dst: x(d),
            src1: x(n),
            src2: value,
            width,
            flags: NO_FLAGS,
        });
    }

    pub fn sub(&mut self, d: u8, n: u8, value: SrcOperand, width: OpWidth) {
        self.op(OpKind::Sub {
            dst: x(d),
            src1: x(n),
            src2: value,
            width,
            flags: NO_FLAGS,
        });
    }

    /// `d = n + offset`, modulo 2^32.
    pub fn add_offset(&mut self, d: u8, n: u8, offset: i32) {
        if offset < 0 {
            self.sub(d, n, imm(offset.unsigned_abs()), W32);
        } else if offset > 0 || d != n {
            self.add(d, n, imm(offset as u32), W32);
        }
    }

    pub fn and(&mut self, d: u8, n: u8, value: SrcOperand, width: OpWidth) {
        self.op(OpKind::And {
            dst: x(d),
            src1: x(n),
            src2: value,
            width,
            flags: NO_FLAGS,
        });
    }

    pub fn and_not(&mut self, d: u8, n: u8, value: SrcOperand, width: OpWidth) {
        self.op(OpKind::AndNot {
            dst: x(d),
            src1: x(n),
            src2: value,
            width,
            flags: NO_FLAGS,
        });
    }

    pub fn or(&mut self, d: u8, n: u8, value: SrcOperand, width: OpWidth) {
        self.op(OpKind::Or {
            dst: x(d),
            src1: x(n),
            src2: value,
            width,
            flags: NO_FLAGS,
        });
    }

    pub fn xor(&mut self, d: u8, n: u8, value: SrcOperand, width: OpWidth) {
        self.op(OpKind::Xor {
            dst: x(d),
            src1: x(n),
            src2: value,
            width,
            flags: NO_FLAGS,
        });
    }

    pub fn not(&mut self, d: u8, n: u8, width: OpWidth) {
        self.op(OpKind::Not {
            dst: x(d),
            src: x(n),
            width,
        });
    }

    /// Shifts by an immediate below the width, or by a register modulo it.
    pub fn shift(&mut self, op: ShiftOp, d: u8, n: u8, amount: SrcOperand, width: OpWidth) {
        let (dst, source, flags) = (x(d), x(n), NO_FLAGS);
        self.op(match op {
            ShiftOp::Lsl => OpKind::Shl {
                dst,
                src: source,
                amount,
                width,
                flags,
            },
            ShiftOp::Lsr => OpKind::Shr {
                dst,
                src: source,
                amount,
                width,
                flags,
            },
            ShiftOp::Asr => OpKind::Sar {
                dst,
                src: source,
                amount,
                width,
                flags,
            },
            ShiftOp::Ror | ShiftOp::Rrx => OpKind::Ror {
                dst,
                src: source,
                amount,
                width,
                flags,
            },
        });
    }

    pub fn shift_imm(&mut self, op: ShiftOp, d: u8, n: u8, amount: u8, width: OpWidth) {
        self.shift(op, d, n, imm(u32::from(amount)), width);
    }

    /// `d = n<lsb + width - 1:lsb>`, zero- or sign-extended to 64 bits when
    /// `signed` and to the operation width otherwise.
    pub fn extract(&mut self, d: u8, n: u8, lsb: u8, width: u8, signed: bool) {
        self.op(OpKind::Bfx {
            dst: x(d),
            src: x(n),
            lsb,
            width_bits: width,
            sign_extend: signed,
            op_width: W64,
        });
    }

    /// `d<lsb + width - 1:lsb> = n<width - 1:0>`; bits 63:32 of `d` are zero.
    pub fn insert(&mut self, d: u8, n: u8, lsb: u8, width: u8) {
        self.op(OpKind::Bfi {
            dst: x(d),
            dst_in: x(d),
            src: x(n),
            lsb,
            width_bits: width,
            op_width: W32,
        });
    }

    /// The low half of a product.
    pub fn mul(&mut self, d: u8, n: u8, m: u8, width: OpWidth) {
        self.op(OpKind::MulU {
            dst_lo: x(d),
            dst_hi: None,
            src1: x(n),
            src2: src(m),
            width,
            flags: NO_FLAGS,
        });
    }

    /// `d = condition != 0 ? n : m`, 32 bits.
    pub fn select(&mut self, d: u8, condition: u8, n: u8, m: u8) {
        self.op(OpKind::Select {
            dst: x(d),
            cond: x(condition),
            src_true: x(n),
            src_false: x(m),
            width: W32,
        });
    }

    /// Sets the sticky xPSR.Q when `condition` is nonzero.
    pub fn saturated_if(&mut self, condition: u8) {
        let set = self.temp();
        self.or(set, STATUS, imm(1 << 27), W32);
        self.select(STATUS, condition, set, STATUS);
    }

    // ------------------------------------------------------------------
    // Guest registers
    // ------------------------------------------------------------------

    /// Prepares for a write of `R[d]`: N and Z from before the instruction that
    /// live in it move away.
    pub fn define(&mut self, d: u8) {
        if self.nz == Result32::Register(d) {
            if self.live_in & flag::NZ != 0 {
                self.mov(RESULT, src(d));
            }
            self.nz = Result32::Register(RESULT);
        }
    }

    /// Completes a write of `R[d]`: the stack pointers ignore bits [1:0].
    pub fn defined(&mut self, d: u8) {
        if d == SP {
            self.and(SP, SP, imm(!3), W32);
        }
    }

    /// `R[d] = value` of a temporary.
    pub fn write(&mut self, d: u8, value: u8) {
        self.define(d);
        if d == SP {
            self.and(SP, value, imm(!3), W32);
        } else {
            self.mov(d, src(value));
        }
    }

    // ------------------------------------------------------------------
    // Flags
    // ------------------------------------------------------------------

    /// Whether the current instruction has to produce any of `flags`.
    pub fn wants(&self, flags: u8) -> bool {
        self.live & flags != 0
    }

    /// N and Z are those of the 32-bit value of `R[n]`.
    pub fn set_nz(&mut self, n: u8) {
        self.nz = Result32::Register(n);
    }

    /// Computes the flags of a test whose result is discarded.
    pub fn result_register(&self) -> u8 {
        RESULT
    }

    pub fn carry_register(&self) -> u8 {
        CARRY
    }

    /// APSR.C as a value of 0 or 1.
    pub fn carry_value(&mut self) -> u8 {
        match self.carry {
            Carry::Register(register) => register,
            Carry::Known(set) => {
                let value = self.temp();
                self.constant(value, u32::from(set));
                value
            }
            Carry::Host => {
                let value = self.temp();
                self.op(OpKind::TestCondition {
                    dst: x(value),
                    cond: Condition::Uge,
                });
                value
            }
        }
    }

    /// Puts C into the host flags, whose other bits become undefined.
    pub fn carry_to_host(&mut self) {
        if self.carry == Carry::Host {
            return;
        }
        let value = self.carry_value();
        // C is "no borrow".
        self.op(OpKind::Cmp {
            src1: x(value),
            src2: imm(1),
            width: W32,
        });
    }

    /// Puts `needed` flags into NZCV. The others become undefined.
    pub fn flags_to_host(&mut self, needed: u8) {
        let lazy_nz = match self.nz {
            Result32::Register(result) if needed & flag::NZ != 0 => Some(result),
            _ => None,
        };
        let lazy_carry = needed & flag::C != 0 && self.carry != Carry::Host;
        if lazy_nz.is_some() || lazy_carry {
            self.merge_flags(needed, lazy_nz, lazy_carry);
        }
        self.nz = Result32::Host;
        self.carry = Carry::Host;
    }

    fn merge_flags(&mut self, needed: u8, lazy_nz: Option<u8>, lazy_carry: bool) {
        let mut kept = needed;
        if lazy_nz.is_some() {
            kept &= !flag::NZ;
        }
        if lazy_carry {
            kept &= !flag::C;
        }
        if let Some(result) = lazy_nz
            && kept == 0
            && (!lazy_carry || self.carry == Carry::Known(false))
        {
            // The test clears C and V.
            self.op(OpKind::Test {
                src1: x(result),
                src2: src(result),
                width: W32,
            });
            return;
        }
        let flags = self.temp();
        if kept != 0 {
            self.read_flags(flags);
            self.and(flags, flags, imm(u32::from(kept) << 28), W32);
        } else {
            self.constant(flags, 0);
        }
        if let Some(result) = lazy_nz {
            let part = self.temp();
            self.and(part, result, imm(1 << 31), W32);
            self.or(flags, flags, src(part), W32);
            // The count of leading zeros is 32, bit 5, only for zero.
            self.op(OpKind::Clz {
                dst: x(part),
                src: x(result),
                width: W32,
            });
            self.shift_imm(ShiftOp::Lsr, part, part, 5, W32);
            self.or(flags, flags, shifted(part, ShiftOp::Lsl, 30), W32);
        }
        if lazy_carry {
            match self.carry {
                Carry::Register(carry) => {
                    self.or(flags, flags, shifted(carry, ShiftOp::Lsl, 29), W32);
                }
                Carry::Known(true) => self.or(flags, flags, imm(1 << 29), W32),
                Carry::Known(false) | Carry::Host => {}
            }
        }
        self.write_flags(flags);
    }

    /// `d = NZCV`, in bits [31:28].
    pub fn read_flags(&mut self, d: u8) {
        self.op(OpKind::Mov {
            dst: x(d),
            src: SrcOperand::Reg(NZCV),
            width: W32,
        });
    }

    /// `NZCV = n`, whose other bits are zero.
    pub fn write_flags(&mut self, n: u8) {
        self.op(OpKind::Mov {
            dst: NZCV,
            src: src(n),
            width: W32,
        });
    }

    /// Whether any of `flags` is outside NZCV.
    pub fn any_lazy(&self, flags: u8) -> bool {
        (flags & flag::NZ != 0 && self.nz != Result32::Host)
            || (flags & flag::C != 0 && self.carry != Carry::Host)
    }

    /// A register that is nonzero when condition `cond` (below 0b1110)
    /// passes; the flag is set when it is nonzero for a failing condition.
    /// `live` are the flags to keep.
    pub fn condition(&mut self, cond: u8, live: u8) -> (VReg, bool) {
        let negated = cond & 1 != 0;
        match cond >> 1 {
            0b000 if let Result32::Register(result) = self.nz => return (x(result), !negated),
            0b010 if let Result32::Register(result) = self.nz => {
                let sign = self.temp();
                self.shift_imm(ShiftOp::Lsr, sign, result, 31, W32);
                return (x(sign), negated);
            }
            0b001 if self.carry != Carry::Host => {
                return (x(self.carry_value()), negated);
            }
            _ => {
                let tested = condition_flags(cond);
                if self.any_lazy(tested) {
                    self.flags_to_host(tested | live);
                }
            }
        }
        let value = VReg::virt(self.next_virtual);
        self.next_virtual += 1;
        self.op(OpKind::TestCondition {
            dst: value,
            cond: match cond {
                0b0000 => Condition::Eq,
                0b0001 => Condition::Ne,
                0b0010 => Condition::Uge,
                0b0011 => Condition::Ult,
                0b0100 => Condition::Negative,
                0b0101 => Condition::Positive,
                0b0110 => Condition::Overflow,
                0b0111 => Condition::NoOverflow,
                0b1000 => Condition::Ugt,
                0b1001 => Condition::Ule,
                0b1010 => Condition::Sge,
                0b1011 => Condition::Slt,
                0b1100 => Condition::Sgt,
                _ => Condition::Sle,
            },
        });
        (value, false)
    }

    /// Ends the current block with a branch to `passed` or `failed` on
    /// condition `cond`. Without a condition control goes to `passed`.
    pub fn branch_if(&mut self, condition: (VReg, bool), passed: BlockId, failed: BlockId) {
        let (value, negated) = condition;
        let (true_target, false_target) = if negated {
            (failed, passed)
        } else {
            (passed, failed)
        };
        self.end(if true_target == false_target {
            Terminator::Branch {
                target: true_target,
            }
        } else {
            Terminator::CondBranch {
                cond: value,
                true_target,
                false_target,
            }
        });
    }
}
