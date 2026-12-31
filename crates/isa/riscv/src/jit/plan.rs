//! Decides for each instruction whether generated code or the runtime executes
//! it.

use rax_model_riscv::{Csr, Insn, Isa, Op, RiscVConfig, Xlen};
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    Address, ArchReg, MemWidth, OpWidth, RiscVReg, SourceArch, SrcOperand, VReg,
};
use rax_smir::lift::riscv::{RiscVExtensions, RiscVLifter};
use rax_smir::lift::{ControlFlow, LiftContext, LiftResult, SmirLifter};

use super::helpers::{Callout, Registers};
use crate::execute::always_traps;

/// How a region executes one instruction.
pub(super) enum Plan {
    Native {
        lifted: LiftResult,
        /// A fault can follow an access that already completed, or has another
        /// cause than the generated access. The interpreter repeats the
        /// instruction to raise it.
        replay_faults: bool,
    },
    /// The runtime executes the instruction between two native blocks.
    Callout { falls_through: bool },
}

/// Lifts instructions with one register and operation numbering.
pub(super) struct Planner {
    config: RiscVConfig,
    /// The hart can translate addresses. A jump table read then needs other
    /// permissions than a load, and cache-block management checks its address.
    translates: bool,
    lifter: RiscVLifter,
    context: LiftContext,
}

impl Planner {
    pub fn new(config: RiscVConfig, translates: bool) -> Self {
        let extensions = extensions_for_isa(&config.isa);
        let (lifter, arch) = match config.xlen {
            Xlen::Rv32 => (RiscVLifter::new_rv32(extensions), SourceArch::RiscV32),
            Xlen::Rv64 => (RiscVLifter::new_rv64(extensions), SourceArch::RiscV64),
        };
        Self {
            config,
            translates,
            lifter,
            context: LiftContext::new(arch),
        }
    }

    pub fn plan(&mut self, pc: u64, insn: &Insn) -> Plan {
        match self.lift(pc, insn) {
            Some((lifted, replay_faults)) => Plan::Native {
                lifted,
                replay_faults,
            },
            None => self.runtime(insn),
        }
    }

    /// Leave `insn` to the runtime.
    pub fn runtime(&self, insn: &Insn) -> Plan {
        Plan::Callout {
            falls_through: falls_through(insn),
        }
    }

    fn lift(&mut self, pc: u64, insn: &Insn) -> Option<(LiftResult, bool)> {
        // The decoder has applied the reserved-field, XLEN and extension checks.
        if always_traps(insn.op) || self.needs_runtime(insn) {
            return None;
        }
        let mut lifted = if manages_cache_block(insn.op) {
            // Direct execution only checks the translation, which this hart
            // does not have.
            let idle = SmirOp::new(self.context.next_op_id(), pc, OpKind::Nop);
            LiftResult::fallthrough(vec![idle], usize::from(insn.len))
        } else {
            let raw = insn.raw.to_le_bytes();
            let bytes = &raw[..usize::from(insn.len)];
            self.lifter.lift_insn(pc, bytes, &mut self.context).ok()?
        };
        if insn.op == Op::CboZero {
            self.zero_whole_block(pc, insn, &mut lifted);
        } else if injects_sign(insn) {
            self.inject_sign(pc, insn, &mut lifted);
        }
        if !self.control_flow_is_native(&lifted.control_flow) {
            return None;
        }
        let replay_faults = access_policy(insn, &lifted)?;
        Some((lifted, replay_faults))
    }

    fn needs_runtime(&self, insn: &Insn) -> bool {
        match insn.op {
            Op::Ecall
            | Op::Ebreak
            | Op::Mret
            | Op::Sret
            | Op::Uret
            | Op::Wfi
            | Op::H3Block
            // The hart may give its host thread away.
            | Op::Pause
            | Op::WrsNto
            | Op::WrsSto
            | Op::FenceI
            | Op::SfenceVm
            | Op::SfenceVma
            | Op::SinvalVma
            | Op::SfenceWInval
            | Op::SfenceInvalIr
            | Op::HfenceGvma
            | Op::HfenceVvma
            | Op::HinvalGvma
            | Op::HinvalVvma
            | Op::ThIcacheIall
            | Op::ThIcacheIalls
            | Op::ThIcacheIpa
            | Op::ThIcacheIva
            | Op::ThSyncI
            | Op::ThSyncIS
            | Op::ThSfenceVmas => true,
            Op::CboInval | Op::CboClean | Op::CboFlush | Op::CmJt | Op::CmJalt => self.translates,
            // Without C, a jump to an address that is only 2-byte aligned traps.
            Op::Jalr => !self.config.isa.c,
            Op::Csrrw | Op::Csrrs | Op::Csrrc | Op::Csrrwi | Op::Csrrsi | Op::Csrrci => {
                !is_unprivileged_state(insn.csr)
            }
            _ => false,
        }
    }

    fn control_flow_is_native(&self, flow: &ControlFlow) -> bool {
        let aligned = |target: u64| self.config.isa.c || target & 0b11 == 0;
        match *flow {
            ControlFlow::Fallthrough | ControlFlow::NextInsn => true,
            ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => aligned(target),
            ControlFlow::CondBranchReg {
                taken, not_taken, ..
            } => aligned(taken) && aligned(not_taken),
            ControlFlow::IndirectBranch { .. } => true,
            _ => false,
        }
    }

    /// Store the 64 bytes of `cbo.zero` at once, so that a fault leaves all of
    /// them unchanged as `RiscVCpu::zero_cache_block` does.
    fn zero_whole_block(&mut self, pc: u64, insn: &Insn, lifted: &mut LiftResult) {
        let base = if insn.rs1 == 0 {
            VReg::Imm(0)
        } else {
            VReg::Arch(ArchReg::RiscV(RiscVReg::X(insn.rs1)))
        };
        let width = match self.config.xlen {
            Xlen::Rv32 => OpWidth::W32,
            Xlen::Rv64 => OpWidth::W64,
        };
        // Direct execution reports the operand of a translated `cbo.zero`, so
        // the runtime aligns the address after translating it.
        let address = self.context.alloc_vreg();
        let kinds = [
            OpKind::Mov {
                dst: address,
                src: SrcOperand::Reg(base),
                width,
            },
            OpKind::Store {
                src: VReg::Imm(0),
                addr: Address::Direct(address),
                width: MemWidth::B64,
            },
        ];
        lifted.ops = kinds
            .into_iter()
            .map(|kind| SmirOp::new(self.context.next_op_id(), pc, kind))
            .collect();
    }

    /// Use the operation of the host for a sign injection. The lifter describes
    /// it with integer operations, for which generated code would move both
    /// operands to general-purpose registers.
    fn inject_sign(&mut self, pc: u64, insn: &Insn, lifted: &mut LiftResult) {
        let float = |n| VReg::Arch(ArchReg::RiscV(RiscVReg::F(n)));
        let fcsr = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(Csr::Fcsr as u16)));
        let kind = OpKind::RvFp {
            dst: float(insn.rd),
            fcsr_dst: fcsr,
            src1: float(insn.rs1),
            src2: float(insn.rs2),
            src3: VReg::Imm(0),
            fcsr_src: fcsr,
            op: insn.op,
            rm_field: 0,
            xlen: match self.config.xlen {
                Xlen::Rv32 => 32,
                Xlen::Rv64 => 64,
            },
        };
        lifted.ops = vec![SmirOp::new(self.context.next_op_id(), pc, kind)];
    }
}

/// Whether `insn` is a sign injection other than a copy of a binary64 number,
/// which the lifter describes as a move.
fn injects_sign(insn: &Insn) -> bool {
    match insn.op {
        Op::FsgnjD => insn.rs1 != insn.rs2,
        Op::FsgnjnD
        | Op::FsgnjxD
        | Op::FsgnjS
        | Op::FsgnjnS
        | Op::FsgnjxS
        | Op::FsgnjH
        | Op::FsgnjnH
        | Op::FsgnjxH => true,
        _ => false,
    }
}

/// Whether `op` cleans, flushes or invalidates a cache block, which changes no
/// memory because the hart has no data cache.
fn manages_cache_block(op: Op) -> bool {
    matches!(op, Op::CboInval | Op::CboClean | Op::CboFlush)
}

/// Describe `insn` for the runtime.
pub(super) fn callout(insn: Insn) -> Callout {
    let csr_access = matches!(
        insn.op,
        Op::Csrrw | Op::Csrrs | Op::Csrrc | Op::Csrrwi | Op::Csrrsi | Op::Csrrci
    );
    Callout {
        registers: exchanged_registers(&insn, csr_access),
        system: if csr_access {
            writes_csr(&insn) && !is_private_state(insn.csr)
        } else {
            matches!(
                insn.op,
                Op::Ecall
                    | Op::Mret
                    | Op::Sret
                    | Op::Uret
                    | Op::FenceI
                    | Op::SfenceVm
                    | Op::SfenceVma
                    | Op::SinvalVma
                    | Op::HfenceGvma
                    | Op::HinvalGvma
                    | Op::ThIcacheIall
                    | Op::ThIcacheIalls
                    | Op::ThIcacheIpa
                    | Op::ThIcacheIva
                    | Op::ThSyncI
                    | Op::ThSyncIS
                    | Op::ThSfenceVmas
            )
        },
        reads_time: csr_access && (insn.csr == Csr::Time as u16 || insn.csr == Csr::TimeH as u16),
        insn,
    }
}

fn exchanged_registers(insn: &Insn, csr_access: bool) -> Registers {
    if csr_access {
        return if is_unprivileged_state(insn.csr) {
            Registers::Scalar
        } else {
            Registers::Operands
        };
    }
    match insn.op {
        op if always_traps(op) => Registers::None,
        Op::Ecall
        | Op::Ebreak
        | Op::Mret
        | Op::Sret
        | Op::Uret
        | Op::Wfi
        | Op::Pause
        | Op::WrsNto
        | Op::WrsSto
        | Op::FenceI
        | Op::SfenceWInval
        | Op::SfenceInvalIr => Registers::None,
        Op::SfenceVma | Op::SinvalVma => Registers::Operands,
        Op::CboInval | Op::CboClean | Op::CboFlush | Op::CmJt | Op::CmJalt | Op::Jalr => {
            Registers::Scalar
        }
        _ => Registers::All,
    }
}

fn writes_csr(insn: &Insn) -> bool {
    // The immediate forms hold their operand in the same field.
    matches!(insn.op, Op::Csrrw | Op::Csrrwi) || insn.rs1 != 0
}

/// Privileged CSRs whose value matters only to an instruction that reads them
/// or to a trap entry.
fn is_private_state(csr: u16) -> bool {
    [
        Csr::Sscratch,
        Csr::Stvec,
        Csr::Sepc,
        Csr::Scause,
        Csr::Stval,
        Csr::Mscratch,
        Csr::Mtvec,
        Csr::Mepc,
        Csr::Mcause,
        Csr::Mtval,
        Csr::Medeleg,
    ]
    .into_iter()
    .any(|known| known as u16 == csr)
}

/// Whether the instruction can retire with the PC after it.
fn falls_through(insn: &Insn) -> bool {
    !always_traps(insn.op)
        && !matches!(
            insn.op,
            Op::Ecall | Op::Ebreak | Op::Mret | Op::Sret | Op::Uret | Op::CmJt | Op::Jal | Op::Jalr
        )
}

/// CSRs without side effects or access checks beyond the ones of the decoder
/// and lifter.
fn is_unprivileged_state(csr: u16) -> bool {
    [
        Csr::Fflags,
        Csr::Frm,
        Csr::Fcsr,
        Csr::Jvt,
        Csr::Vstart,
        Csr::Vxsat,
        Csr::Vxrm,
        Csr::Vcsr,
        Csr::Vl,
        Csr::Vtype,
        Csr::Vlenb,
    ]
    .into_iter()
    .any(|known| known as u16 == csr)
}

/// Admit the memory accesses of a lifted instruction and tell whether a fault
/// is replayed. `None` leaves the instruction to the runtime.
fn access_policy(insn: &Insn, lifted: &LiftResult) -> Option<bool> {
    let mut accesses = 0;
    let mut stores = 0;
    let mut register_written = false;
    let mut writes_before_access = false;
    for op in &lifted.ops {
        match op.kind {
            OpKind::Syscall { .. } | OpKind::Breakpoint | OpKind::Undefined { .. } => return None,
            // The vector helper raises the exact fault itself.
            OpKind::RvVector { .. } => continue,
            _ => {}
        }
        let writes = op.kind.writes_memory();
        if writes || op.kind.reads_memory() {
            accesses += 1;
            stores += usize::from(writes);
            writes_before_access = register_written;
        }
        register_written |= op
            .kind
            .dests()
            .iter()
            .any(|register| matches!(register, VReg::Arch(_)));
    }
    let table_jump = matches!(insn.op, Op::CmJt | Op::CmJalt);
    if accesses <= 1 {
        return Some(table_jump);
    }
    if completes_in_parts(insn.op) {
        return Some(false);
    }
    (stores == 0 && !writes_before_access).then_some(true)
}

/// Whether the generated code for `insn` accesses memory, itself or in a helper.
pub(super) fn accesses_memory(insn: &Insn, lifted: &LiftResult) -> bool {
    const OP_V: u32 = 0x57;
    lifted.ops.iter().any(|op| match op.kind {
        OpKind::RvVector { .. } => insn.raw & 0x7f != OP_V,
        _ => op.kind.reads_memory() || op.kind.writes_memory(),
    })
}

/// The stack instructions and T-Head store pairs expand to accesses in the
/// order of direct execution, which also keeps the ones before a fault.
pub(super) fn completes_in_parts(op: Op) -> bool {
    matches!(
        op,
        Op::CmPush | Op::CmPop | Op::CmPopRet | Op::CmPopRetz | Op::ThSdd | Op::ThSwd
    )
}

fn extensions_for_isa(isa: &Isa) -> RiscVExtensions {
    RiscVExtensions {
        m: isa.m,
        a: isa.a,
        f: isa.f,
        d: isa.d,
        q: isa.q,
        c: isa.c,
        zicsr: isa.zicsr,
        zifencei: isa.zifencei,
        zihintpause: isa.zihintpause,
        zihintntl: isa.zihintntl,
        zacas: isa.zacas,
        zawrs: isa.zawrs,
        zicbom: isa.zicbom,
        zicboz: isa.zicboz,
        zicbop: isa.zicbop,
        zba: isa.zba,
        zbb: isa.zbb,
        zbc: isa.zbc,
        zbs: isa.zbs,
        zicond: isa.zicond,
        zfa: isa.zfa,
        zbkb: isa.zbkb,
        zfh: isa.zfh,
        zbkx: isa.zbkx,
        zknh: isa.zknh,
        zksh: isa.zksh,
        zksed: isa.zksed,
        zkne: isa.zkne,
        zknd: isa.zknd,
        zcb: isa.zcb,
        zcmp: isa.zcmp,
        zcmt: isa.zcmt,
        zclsd: isa.zclsd,
        zilsd: isa.zilsd,
        h: isa.h,
        svinval: isa.svinval,
        v: isa.v,
        xsoteria: isa.xsoteria,
        xandes: isa.xandes,
        xthead: isa.xthead,
        xhazard3: isa.xhazard3,
        xida_sltw: isa.xida_sltw,
    }
}

#[cfg(test)]
mod tests {
    use rax_model_riscv::decode;

    use super::*;

    /// Integer operations would take both operands to general-purpose registers
    /// of the host and the result back.
    #[test]
    fn a_sign_injection_is_one_operation() {
        let config = RiscVConfig::rv64gc();
        let mut planner = Planner::new(config, false);
        for format in [0b00, 0b01, 0b10] {
            for form in 0..3 {
                for rs2 in [11, 12] {
                    let word = 0b00100 << 27 | format << 25 | rs2 << 20 | 11 << 15;
                    let word = word | form << 12 | 10 << 7 | 0x53;
                    let insn = decode(word, config.xlen, &config.isa);
                    let Plan::Native { lifted, .. } = planner.plan(0, &insn) else {
                        panic!("{:?} has no generated code", insn.op);
                    };
                    let kinds: Vec<_> = lifted.ops.iter().map(|op| &op.kind).collect();
                    let is_copy = insn.op == Op::FsgnjD && rs2 == 11;
                    match kinds[..] {
                        [OpKind::Mov { .. }] => assert!(is_copy, "{word:#x}"),
                        [OpKind::RvFp { .. }] => assert!(!is_copy, "{word:#x}"),
                        _ => panic!("{word:#x}: {kinds:?}"),
                    }
                }
            }
        }
    }
}
