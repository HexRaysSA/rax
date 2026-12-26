//! Runs of loads and stores that share one probe of the inline TLB.
//!
//! The PUSH and POP instructions at the ends of a function and the moves that
//! copy the fields of a structure are adjacent instructions with one base
//! register. The probe of a run covers all of its bytes. No instruction of the
//! run can fault behind a hit, so they execute together, and RSP changes once.
//! Behind a miss, a copy of the run at the end of the code executes one
//! instruction after the other.

use std::ops::Range;

use super::super::{X86_64Lowerer, X86Emitter};
use super::fast_tlb::{fast_tlb_live_phys_reg, host_supports_lahf_lm};
use super::status_flags::FlagUse;
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::ir::SmirBlock;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{
    Address, ArchReg, DispSize, MemWidth, OpWidth, SignExtend, SrcOperand, VReg, X86Reg,
};

/// Largest distance between the first and the last byte of a run. Every
/// displacement from its start fits into 8 bits.
const MAX_SPAN: i64 = 64;

const RSP: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rsp));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunValue {
    /// Encoding of a guest GPR.
    Register(u8),
    Immediate(i64),
}

/// The access of one instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RunAccess {
    is_load: bool,
    value: RunValue,
    /// Distance from the base register as it is in front of the run.
    offset: i64,
    /// 4 or 8 bytes. A load of 4 bytes clears the upper half of its register.
    width: MemWidth,
}

/// An instruction that can be part of a run.
struct RunInstruction {
    base: VReg,
    /// The address wraps at 32 bits.
    is_narrow: bool,
    access: RunAccess,
    /// What it adds to RSP.
    step: i64,
}

/// Adjacent blocks of the layout, with one instruction each.
#[derive(Debug)]
pub(in super::super) struct AccessRun {
    base: VReg,
    is_narrow: bool,
    accesses: Vec<RunAccess>,
    /// Range of the offsets.
    bytes: Range<i64>,
    /// What the run adds to RSP.
    step: i64,
}

/// Blocks `first` to `last` of the layout, behind a miss.
pub(in super::super) struct MissedRun {
    pub(in super::super) first: usize,
    pub(in super::super) last: usize,
    /// Number of the first instruction since the last one that has been counted.
    pub(in super::super) count: i32,
    /// `rel32` field of the jump of the miss.
    miss: usize,
    /// Hot code behind the run.
    resume: usize,
}

impl RunInstruction {
    /// `step` is what the run in front of the instruction adds to RSP.
    fn of(block: &SmirBlock, step: i64) -> Option<Self> {
        if block.ops.iter().any(|op| op.x86_hint.is_some()) {
            return None;
        }
        let (first, second) = match block.ops.as_slice() {
            [first] => (&first.kind, None),
            [first, second] => (&first.kind, Some(&second.kind)),
            _ => return None,
        };
        // PUSH changes RSP in front of its store, and POP behind its load.
        let (access, change) = match (first, second) {
            (_, None) => (first, 0),
            (OpKind::Sub { .. }, Some(store @ OpKind::Store { .. })) => (store, -1),
            (OpKind::Load { .. }, Some(OpKind::Add { .. })) => (first, 1),
            _ => return None,
        };
        let (is_load, value, addr, width) = match access {
            OpKind::Load {
                dst,
                addr,
                width,
                sign: SignExtend::Zero,
            } => (true, *dst, addr, *width),
            OpKind::Store { src, addr, width } => (false, *src, addr, *width),
            _ => return None,
        };
        if !matches!(width, MemWidth::B4 | MemWidth::B8) {
            return None;
        }
        let (base, displacement, is_narrow) = base_and_displacement(addr)?;
        let size = i64::from(width.bytes());
        if change != 0 {
            let update = if change < 0 { first } else { second? };
            let stack_width = if is_narrow {
                OpWidth::W32
            } else {
                OpWidth::W64
            };
            if (base, displacement) != (RSP, 0) || !is_stack_update(update, size, stack_width) {
                return None;
            }
        }
        let value = match value {
            VReg::Imm(value) if !is_load => RunValue::Immediate(value),
            VReg::Arch(ArchReg::X86(register)) => RunValue::Register(register.gpr_index()?),
            _ => return None,
        };
        // RSP keeps its old value until the end of the run.
        if base == RSP && value == RunValue::Register(4) {
            return None;
        }
        let moved = if base == RSP { step } else { 0 };
        let first_byte = if change < 0 { -size } else { displacement };
        Some(Self {
            base,
            is_narrow,
            access: RunAccess {
                is_load,
                value,
                offset: first_byte.checked_add(moved)?,
                width,
            },
            step: change * size,
        })
    }

    fn bytes(&self) -> Range<i64> {
        let start = self.access.offset;
        start..start.saturating_add(i64::from(self.access.width.bytes()))
    }

    /// Whether the instruction loads its own base register.
    fn replaces_base(&self) -> bool {
        let RunValue::Register(register) = self.access.value else {
            return false;
        };
        self.access.is_load && gpr_index(self.base) == Some(register)
    }
}

fn gpr_index(register: VReg) -> Option<u8> {
    match register {
        VReg::Arch(ArchReg::X86(register)) => register.gpr_index(),
        _ => None,
    }
}

/// Base register and displacement of an address, and whether it wraps at 32
/// bits.
fn base_and_displacement(addr: &Address) -> Option<(VReg, i64, bool)> {
    let (addr, is_narrow) = match addr {
        Address::X86Addr32(inner) => (inner.as_ref(), true),
        _ => (addr, false),
    };
    let (base, displacement) = match addr {
        Address::Direct(base) => (*base, 0),
        Address::BaseOffset { base, offset, .. } => (*base, *offset),
        _ => return None,
    };
    gpr_index(base)?;
    Some((base, displacement, is_narrow))
}

/// Whether the operation is the change of RSP by `size` bytes in PUSH or POP.
fn is_stack_update(kind: &OpKind, size: i64, stack_width: OpWidth) -> bool {
    match kind {
        OpKind::Sub {
            dst,
            src1,
            src2: SrcOperand::Imm(amount),
            width,
            flags: FlagUpdate::None,
        }
        | OpKind::Add {
            dst,
            src1,
            src2: SrcOperand::Imm(amount),
            width,
            flags: FlagUpdate::None,
        } => (*dst, *src1, *amount, *width) == (RSP, RSP, size, stack_width),
        _ => false,
    }
}

impl AccessRun {
    /// Longest run that starts with the first of `blocks`. `continues` tells for
    /// each block whether it only accesses memory and is the only way to the
    /// next one, which then counts its instruction.
    fn at_start(blocks: &[&SmirBlock], continues: &[bool]) -> Option<Self> {
        let mut run: Option<Self> = None;
        let candidates = continues.iter().take_while(|&&continues| continues).count();
        for block in &blocks[..candidates] {
            let step = run.as_ref().map_or(0, |run| run.step);
            let Some(next) = RunInstruction::of(block, step) else {
                break;
            };
            let bytes = next.bytes();
            match &mut run {
                None => {
                    run = Some(Self {
                        base: next.base,
                        is_narrow: next.is_narrow,
                        accesses: vec![next.access],
                        bytes,
                        step: next.step,
                    });
                }
                Some(run) => {
                    let (start, end) = (
                        run.bytes.start.min(bytes.start),
                        run.bytes.end.max(bytes.end),
                    );
                    if (run.base, run.is_narrow) != (next.base, next.is_narrow)
                        || end.checked_sub(start).is_none_or(|span| span > MAX_SPAN)
                    {
                        break;
                    }
                    run.bytes = start..end;
                    run.accesses.push(next.access);
                    run.step += next.step;
                }
            }
            if next.replaces_base() {
                break;
            }
        }
        run.filter(|run| run.accesses.len() > 1)
    }

    pub(in super::super) fn len(&self) -> usize {
        self.accesses.len()
    }

    fn stores(&self) -> bool {
        self.accesses.iter().any(|access| !access.is_load)
    }

    /// Address of the first byte.
    fn address(&self) -> Address {
        let address = Address::BaseOffset {
            base: self.base,
            offset: self.bytes.start,
            disp_size: DispSize::Auto,
        };
        if self.is_narrow {
            Address::X86Addr32(Box::new(address))
        } else {
            address
        }
    }
}

/// For each block of the layout, the run that starts with it. `combined` tells
/// whether a block leaves its count to the next one.
pub(in super::super) fn access_runs(
    blocks: &[&SmirBlock],
    flag_uses: &[FlagUse],
    combined: &[bool],
) -> Vec<Option<AccessRun>> {
    let continues: Vec<bool> = flag_uses
        .iter()
        .zip(combined)
        .map(|(&flag_use, &combined)| combined && flag_use == FlagUse::Access)
        .collect();
    let mut runs: Vec<Option<AccessRun>> = blocks.iter().map(|_| None).collect();
    let mut index = 0;
    while index < blocks.len() {
        let run = AccessRun::at_start(&blocks[index..], &continues[index..]);
        let length = run.as_ref().map_or(1, AccessRun::len);
        runs[index] = run;
        index += length;
    }
    runs
}

impl X86_64Lowerer {
    /// Whether memory accesses use the inline TLB and the shared helper calls.
    pub(in super::super) fn has_access_runs(&self) -> bool {
        self.mem_helpers && self.shared_code.is_some()
    }

    /// Emit the hot code of a run whose first block is at `first` of the
    /// layout. `count` is the number of its first instruction since the last one
    /// that has been counted. Returns what [`Self::begin_missed_run`] needs.
    pub(in super::super) fn emit_access_run(
        &mut self,
        run: &AccessRun,
        first: usize,
        count: i32,
    ) -> Result<MissedRun, LowerError> {
        let use_lahf = host_supports_lahf_lm();
        let Some(address) = self.classify_fast_tlb_addr(&run.address()) else {
            return Err(LowerError::UnsupportedOp {
                op: "memory access run without a base register".to_string(),
            });
        };
        let size = (run.bytes.end - run.bytes.start) as i32;
        // A page that permits stores permits loads as well.
        let miss = self.emit_fast_tlb_probe(address, !run.stores(), size, 1, 0, use_lahf);

        let uses_state = run.step != 0
            || run
                .accesses
                .iter()
                .any(|access| matches!(access.value, RunValue::Register(4 | 5 | 16..)));
        if uses_state {
            self.emit_load_state_ptr_rdi();
        }
        for access in &run.accesses {
            let displacement = (access.offset - run.bytes.start) as i32;
            if access.is_load {
                self.emit_run_load(access, displacement);
            } else {
                self.emit_run_store(access, displacement);
            }
        }
        if run.step != 0 {
            self.emit_run_stack_change(run);
        }
        self.emit_fast_tlb_release(use_lahf);
        Ok(MissedRun {
            first,
            last: first + run.len() - 1,
            count,
            miss,
            resume: self.code.position(),
        })
    }

    /// Load from `displacement` behind the host address in RSI. RAX is free,
    /// and RDI is the state pointer if the register is in the state.
    fn emit_run_load(&mut self, access: &RunAccess, displacement: i32) {
        let RunValue::Register(register) = access.value else {
            unreachable!("a load has a destination");
        };
        let width = access.width.to_op_width().unwrap_or(OpWidth::W64);
        let (rax, rsi) = (PhysReg::Rax, PhysReg::Rsi);
        let mut emitter = X86Emitter::new(&mut self.code);
        if let Some(register) = fast_tlb_live_phys_reg(register) {
            emitter.emit_mov_rm(register, rsi, displacement, width);
            return;
        }
        emitter.emit_mov_rm(rax, rsi, displacement, width);
        self.emit_fast_tlb_write_guest_gpr(register, rax, PhysReg::Rdi);
    }

    /// Store to `displacement` behind the host address in RSI, as
    /// [`Self::emit_run_load`].
    fn emit_run_store(&mut self, access: &RunAccess, displacement: i32) {
        let width = access.width.to_op_width().unwrap_or(OpWidth::W64);
        let (rax, rsi) = (PhysReg::Rax, PhysReg::Rsi);
        let source = match access.value {
            RunValue::Immediate(value) => {
                let fits = width == OpWidth::W32 || i32::try_from(value).is_ok();
                if fits {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    let disp_size = DispSize::Auto;
                    emitter.emit_mov_mi_disp(rsi, displacement, disp_size, value, width);
                    return;
                }
                self.emit_movabs(rax.encoding(), value as u64);
                rax
            }
            RunValue::Register(register) => match fast_tlb_live_phys_reg(register) {
                Some(register) => register,
                None => {
                    self.emit_fast_tlb_read_guest_gpr(rax, register, PhysReg::Rdi);
                    rax
                }
            },
        };
        X86Emitter::new(&mut self.code).emit_mov_mr(rsi, displacement, source, width);
    }

    /// Add the step of the run to RSP. RDI is the state pointer, and RAX is
    /// free.
    fn emit_run_stack_change(&mut self, run: &AccessRun) {
        const GUEST_RSP: i32 = 4 * 8;
        let (rax, rdi) = (PhysReg::Rax, PhysReg::Rdi);
        let mut emitter = X86Emitter::new(&mut self.code);
        if run.is_narrow {
            emitter.emit_mov_rm(rax, rdi, GUEST_RSP, OpWidth::W32);
            emitter.emit_add_ri(rax, run.step, OpWidth::W32);
            emitter.emit_mov_mr(rdi, GUEST_RSP, rax, OpWidth::W64);
        } else {
            let disp_size = DispSize::Auto;
            emitter.emit_alu_mi_disp(0, rdi, GUEST_RSP, disp_size, run.step, OpWidth::W64);
        }
    }

    /// Start with the code of a missed run. The guest registers and flags are as
    /// in front of it.
    pub(in super::super) fn begin_missed_run(&mut self, run: &MissedRun) -> Result<(), LowerError> {
        self.patch_rel32_to_current(run.miss)?;
        self.emit_fast_tlb_slow_restore(host_supports_lahf_lm());
        self.begin_unparked_code();
        Ok(())
    }

    /// Return to the hot code behind the last instruction of a missed run.
    pub(in super::super) fn end_missed_run(&mut self, run: &MissedRun) {
        self.begin_unparked_code();
        self.code.emit_u8(0xE9); // jmp .resume
        let field = self.code.position();
        self.code
            .emit_i32((run.resume as i64 - (field as i64 + 4)) as i32);
    }
}
