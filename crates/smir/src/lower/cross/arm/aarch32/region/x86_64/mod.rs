//! x86-64 host code for AArch32 regions.
//!
//! Eleven guest registers live in host registers and R8-R11 in the state
//! block. The condition flags are bytes of the state block, written with
//! SETcc when a later instruction or an exit can see them. A conditional
//! branch right after the instruction that set the flags uses EFLAGS.
//!
//! The extension registers are in memory, and XMM8-XMM15 have
//! [copies](copies) of some.
//!
//! The code needs SSE4.1, which the host check covers. It uses FMA, F16C,
//! AVX2, AES-NI and PCLMULQDQ where the host has them.
//!
//! MXCSR has the rounding mode of the guest's FPSCR while region code runs,
//! and collects the exceptions that native arithmetic raises. The entry, the
//! exit and the service call switch the rounding mode.

mod alu;
mod asm;
mod bits;
mod brain;
mod byte_order;
mod copies;
mod crypto;
mod estimate;
mod exceptions;
mod float;
mod flush;
mod half;
mod half_arithmetic;
mod hash;
mod jumps;
mod media;
mod memory;
mod modes;
mod multiply;
mod product;
mod rounding;
mod saturate;
mod scalar;
mod shift;
mod simd;
mod sse;
mod structures;
mod sync;
mod system;
mod vector;

use super::copies::{Access, BlockCopies};
use super::emit::{FloatControl, HostEmitter, Label, Route, RuntimeUse};
use super::op::{CalloutFlow, Exclusive, Insn, Op, PcWrite, Value, flags};
use super::simd::SimdOp;
use super::windows::Window;
use super::{Class, RegionConfig, RuntimeCode};
use crate::abi::aarch32::region::{A32_SERVICE_JUMP, A32_SITE_FIND, A32JumpTable, A32NativeState};
use asm::{
    Arith, Assembler, Cond, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX,
    RSI, RSP, Reg, Rm, ShiftOp, mem,
};
use copies::Copies;
use exceptions::MXCSR_FLAGS;
use rax_model_arm::decoder::Condition;

pub(super) use exceptions::take_exceptions;

/// Points to the [`A32NativeState`].
const STATE: Reg = RBP;

/// Host registers of R0-R14. Those without one are in the state block.
const GUEST: [Option<Reg>; 15] = [
    Some(RBX),
    Some(RSI),
    Some(RDI),
    Some(R8),
    Some(R9),
    Some(R10),
    Some(R11),
    Some(R12),
    None,
    None,
    None,
    None,
    Some(R15),
    Some(R13),
    Some(R14),
];

const N: Rm = state(A32NativeState::FLAGS_OFFSET);
const Z: Rm = state(A32NativeState::FLAGS_OFFSET + 1);
const C: Rm = state(A32NativeState::FLAGS_OFFSET + 2);
const V: Rm = state(A32NativeState::FLAGS_OFFSET + 3);
const SATURATED: Rm = state(A32NativeState::SATURATED_OFFSET);
const GE_MASK: Rm = state(A32NativeState::GE_MASK_OFFSET);
const BUDGET: Rm = state(A32NativeState::BUDGET_OFFSET);
const GUEST_MXCSR: Rm = state(A32NativeState::FP_CONTROL_OFFSET);
const HOST_MXCSR: Rm = state(A32NativeState::HOST_FP_CONTROL_OFFSET);

/// A field of the state block.
const fn state(offset: u32) -> Rm {
    Rm::Mem {
        base: STATE,
        disp: offset as i32,
    }
}

/// The location of a guest register between instructions.
fn guest(register: u8) -> Rm {
    match GUEST[usize::from(register)] {
        Some(host) => Rm::Reg(host),
        None => state(A32NativeState::R_OFFSET + 4 * u32::from(register)),
    }
}

/// Code placed after the region.
enum Stub {
    /// Returns the charge and leaves with the block unexecuted.
    Budget {
        entry: Label,
        instructions: u32,
        start: u64,
    },
    /// Calls the runtime with the address in EAX.
    Service {
        entry: Label,
        site: u32,
        retry: Label,
        resume: Label,
    },
}

/// What EFLAGS hold after an instruction that set the guest flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostFlags {
    /// An addition: CF is C.
    Add,
    /// A subtraction: CF is the inverse of C.
    Sub,
    /// Only SF and ZF are those of the guest.
    Logical,
}

/// Optional extensions of the host.
#[derive(Clone, Copy, Debug, Default)]
struct HostFeatures {
    f16c: bool,
    fma: bool,
    avx2: bool,
    aes: bool,
    pclmulqdq: bool,
}

impl HostFeatures {
    /// Those that code for `config` can use.
    fn of(config: &RegionConfig) -> Self {
        if config.baseline_host {
            return HostFeatures::default();
        }
        HostFeatures {
            f16c: std::arch::is_x86_feature_detected!("f16c"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            aes: std::arch::is_x86_feature_detected!("aes"),
            pclmulqdq: std::arch::is_x86_feature_detected!("pclmulqdq"),
        }
    }
}

/// How a data-processing operation of the extension registers is executed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Strategy {
    /// By host code for every operand.
    Inline,
    /// By host code that finds the operands and results for which the host
    /// differs from the guest and leaves those to the runtime.
    Checked,
    /// By the runtime.
    Helper,
}

pub(super) struct Emitter {
    asm: Assembler,
    config: RegionConfig,
    features: HostFeatures,
    stubs: Vec<Stub>,
    exit: Label,
    /// Asks the runtime for the block at the address in EAX.
    miss: Label,
    /// The guest flags in EFLAGS, valid at this code position only.
    host_flags: Option<(HostFlags, usize)>,
    /// The singles of a vector operation are halves that the code widened.
    widened: bool,
    /// Code at this point runs after the code before it.
    falls_through: bool,
    copies: Copies,
    route: Route,
    /// The number for the service call of the current instruction.
    site: u32,
}

/// The emitted code uses SSE4.1. An operating system that runs 64-bit
/// processes saves the XMM registers.
pub(super) fn supported() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

impl HostEmitter for Emitter {
    const COPIES: usize = copies::COUNT;

    fn new(config: &RegionConfig) -> Self {
        let mut asm = Assembler::default();
        let exit = asm.new_label();
        let miss = asm.new_label();
        Emitter {
            asm,
            config: *config,
            features: HostFeatures::of(config),
            stubs: Vec::new(),
            exit,
            miss,
            host_flags: None,
            widened: false,
            falls_through: false,
            copies: Copies::new(),
            route: Route::default(),
            site: 0,
        }
    }

    fn new_label(&mut self) -> Label {
        self.asm.new_label()
    }

    fn new_block_label(&mut self, _control: FloatControl, copies: BlockCopies) -> Label {
        let label = self.asm.new_label();
        self.copies.plan(label, copies);
        label
    }

    fn bind(&mut self, label: Label) {
        self.arrive_at_label(label, self.falls_through);
        self.falls_through = true;
        self.asm.bind(label);
        self.host_flags = None;
    }

    fn position(&self) -> usize {
        self.asm.position()
    }

    fn enter_block(&mut self, instructions: u32, reserve: u32, start: u64) {
        let entry = self.asm.new_label();
        self.charge(instructions);
        if reserve == 0 {
            self.asm.jcc(Cond::Sign, entry);
        } else {
            self.asm.arith_imm(Arith::Cmp, BUDGET, reserve);
            self.asm.jcc(Cond::Less, entry);
        }
        self.stubs.push(Stub::Budget {
            entry,
            instructions,
            start,
        });
    }

    fn charge(&mut self, instructions: u32) {
        self.asm.arith_imm(Arith::Sub, BUDGET, instructions);
    }

    fn jump(&mut self, label: Label) {
        self.provide_copies(label);
        self.asm.jmp(label);
        self.falls_through = false;
    }

    fn jump_if(&mut self, condition: Condition, label: Label) {
        let at = self.asm.position();
        let fused = self
            .host_flags
            .filter(|&(_, position)| position == at)
            .and_then(|(kind, _)| host_condition(kind, condition));
        // The loads leave EFLAGS alone.
        self.provide_copies(label);
        if let Some(condition) = fused {
            self.asm.jcc(condition, label);
            // The branch leaves EFLAGS for the next condition.
            self.host_flags = self.host_flags.map(|(kind, _)| (kind, self.asm.position()));
            return;
        }
        let condition = self.test_condition(condition);
        if let Some(condition) = condition {
            self.asm.jcc(condition, label);
        } else {
            self.asm.jmp(label);
        }
    }

    fn jump_if_register(&mut self, rn: u8, nonzero: bool, label: Label) {
        self.provide_copies(label);
        self.asm.arith_imm(Arith::Cmp, guest(rn), 0);
        let condition = if nonzero { Cond::NotEqual } else { Cond::Equal };
        self.asm.jcc(condition, label);
    }

    fn leave(&mut self, target: u64) {
        let slot = A32JumpTable::index(target as u32) as u32 * 16;
        self.asm
            .mov_64(RCX, state(A32NativeState::JUMP_TABLE_OFFSET));
        self.load_target(target);
        self.asm.cmp_mem_64(mem(RCX, slot), RAX);
        self.asm.jcc(Cond::NotEqual, self.miss);
        self.asm.jmp_indirect(mem(RCX, slot + 8));
    }

    fn needs_entry(&self, label: Label) -> bool {
        self.copies.relies_on_copies(label)
    }

    fn enter_from_outside(&mut self, label: Label) {
        self.lose_copies();
        self.jump(label);
    }

    fn register_accesses(&mut self) -> Vec<Access> {
        self.take_accesses()
    }

    fn set_route(&mut self, route: Route) {
        if let Some(retreat) = route.retreat {
            // The code goes there from any point of an instruction.
            self.copies.provide_nothing(retreat);
        }
        self.route = route;
    }

    fn open_window(&mut self, window: &Window, miss: Label) {
        self.copies.provide_nothing(miss);
        self.translate_window(window, miss);
    }

    fn set_register(&mut self, rd: u8, value: u32) {
        self.asm.mov_imm(guest(rd), value);
    }

    fn instruction(&mut self, insn: &Insn, site: u32, live: u8) -> Class {
        self.site = site;
        if let Some(class) = self
            .alu(insn, live)
            .or_else(|| self.multiply(insn, live))
            .or_else(|| self.media(insn))
            .or_else(|| self.memory(insn, site))
            .or_else(|| self.synchronization(insn, site))
            .or_else(|| self.simd(insn, site))
        {
            return class;
        }
        self.control(insn, site)
    }

    fn paired_load(&mut self, access: &Exclusive, load: u32, site: u32) {
        self.load_of_pair(access, load, site);
    }

    fn paired_store(&mut self, rd: u8, access: &Exclusive, site: u32) {
        self.store_of_pair(rd, access, site);
    }

    fn unpaired_store(&mut self, rd: u8, access: &Exclusive, site: u32) {
        self.store_without_pair(rd, access, site);
    }

    fn runtime_use(&self, op: &SimdOp) -> RuntimeUse {
        match self.strategy(op) {
            Strategy::Inline => RuntimeUse::Never,
            Strategy::Checked => RuntimeUse::Sometimes,
            Strategy::Helper => RuntimeUse::Always,
        }
    }

    fn float_control(&self, _op: &Op) -> Option<FloatControl> {
        // The code of an operation does not change MXCSR.
        None
    }

    fn stubs_due(&self) -> bool {
        // Every branch reaches 2 GiB.
        false
    }

    fn flush_stubs(&mut self) {}

    fn finish(mut self) -> Vec<u8> {
        for stub in std::mem::take(&mut self.stubs) {
            self.stub(stub);
        }
        self.find_target();
        self.asm.bind(self.exit);
        self.asm.jmp_indirect(state(A32NativeState::EXIT_OFFSET));
        self.asm.finish()
    }
}

/// The host condition for a guest condition while EFLAGS hold the guest
/// flags.
fn host_condition(kind: HostFlags, condition: Condition) -> Option<Cond> {
    let host = match condition {
        Condition::EQ => Cond::Equal,
        Condition::NE => Cond::NotEqual,
        Condition::MI => Cond::Sign,
        Condition::PL => Cond::NoSign,
        _ if kind == HostFlags::Logical => return None,
        Condition::VS => Cond::Overflow,
        Condition::VC => Cond::NoOverflow,
        Condition::GE => Cond::GreaterEqual,
        Condition::LT => Cond::Less,
        Condition::GT => Cond::Greater,
        Condition::LE => Cond::LessEqual,
        Condition::CS if kind == HostFlags::Add => Cond::Below,
        Condition::CC if kind == HostFlags::Add => Cond::AboveEqual,
        Condition::CS => Cond::AboveEqual,
        Condition::CC => Cond::Below,
        Condition::HI if kind == HostFlags::Sub => Cond::Above,
        Condition::LS if kind == HostFlags::Sub => Cond::BelowEqual,
        _ => return None,
    };
    Some(host)
}

impl Emitter {
    /// Compares the stored flags so that the returned condition holds if
    /// `condition` does. `None` stands for always. Uses EAX.
    fn test_condition(&mut self, condition: Condition) -> Option<Cond> {
        let (flag, set) = match condition {
            Condition::EQ => (Z, true),
            Condition::NE => (Z, false),
            Condition::CS => (C, true),
            Condition::CC => (C, false),
            Condition::MI => (N, true),
            Condition::PL => (N, false),
            Condition::VS => (V, true),
            Condition::VC => (V, false),
            Condition::HI | Condition::LS => {
                // C and not Z is C above Z for values of 0 and 1.
                self.asm.zero_extend_8(RAX, C);
                self.asm.arith_8(Arith::Cmp, RAX, Z);
                return Some(if condition == Condition::HI {
                    Cond::Above
                } else {
                    Cond::BelowEqual
                });
            }
            Condition::GE | Condition::LT => {
                self.asm.zero_extend_8(RAX, N);
                self.asm.arith_8(Arith::Cmp, RAX, V);
                return Some(if condition == Condition::GE {
                    Cond::Equal
                } else {
                    Cond::NotEqual
                });
            }
            Condition::GT | Condition::LE => {
                self.asm.zero_extend_8(RAX, N);
                self.asm.arith_8(Arith::Xor, RAX, V);
                self.asm.arith_8(Arith::Or, RAX, Z);
                return Some(if condition == Condition::GT {
                    Cond::Equal
                } else {
                    Cond::NotEqual
                });
            }
            Condition::AL | Condition::NV => return None,
        };
        self.asm.arith_imm_8(Arith::Cmp, flag, 0);
        Some(if set { Cond::NotEqual } else { Cond::Equal })
    }

    /// Branches, status transfers and callouts.
    fn control(&mut self, insn: &Insn, site: u32) -> Class {
        match &insn.op {
            Op::Nop => {}
            Op::Barrier => self.asm.mfence(),
            Op::ReadStatus { rd } => self.read_status(*rd),
            Op::WriteFlags { source, nzcvq, ge } => self.write_flags(*source, *nzcvq, *ge),
            &Op::WriteStatus {
                source,
                nzcvq,
                ge,
                masks,
                fixed,
            } => self.write_status(source, (nzcvq, ge), (masks, fixed), site),
            Op::ReadSavedStatus { rd, readable } => self.read_saved_status(*rd, *readable),
            Op::WriteSavedStatus { source, mask } => self.write_saved_status(*source, *mask),
            Op::ReadThreadId { rd, which } => {
                self.asm.mov(RAX, state(which.state_offset()));
                self.asm.store(guest(*rd), RAX);
            }
            Op::WriteThreadId { rt, which } => {
                self.asm.mov(RAX, guest(*rt));
                self.asm.store(state(which.state_offset()), RAX);
            }
            Op::ReadSystemControl { rd } => {
                self.asm
                    .mov(RAX, state(A32NativeState::SYSTEM_CONTROL_OFFSET));
                self.asm.store(guest(*rd), RAX);
            }
            Op::ReadSystemRegister { rd, source } => self.read_system_register(*rd, *source),
            &Op::WriteSystemRegister { rt, offset, mask } => {
                self.write_system_register(rt, offset, mask);
            }
            &Op::SelectTranslation {
                rt,
                change,
                offset,
                mask,
                next,
            } => self.select_translation(rt, change, (offset, mask), next, site),
            &Op::KeepSystemRegister {
                rt,
                offset,
                mask,
                ones,
                kept,
            } => self.keep_system_register(rt, offset, (mask, ones, kept), site),
            Op::SupervisorCall { link } => self.supervisor_call(*link, site),
            Op::BranchRegister {
                target,
                link,
                write,
            } => {
                self.load_value(RAX, *target);
                if let Some(link) = link {
                    self.asm.mov_imm(guest(14), *link);
                }
                self.leave_to_value(*write);
            }
            Op::BranchLinkSuffix {
                offset,
                link,
                exchange,
            } => {
                self.asm.mov(RAX, guest(14));
                self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), *offset);
                self.asm.mov_imm(guest(14), *link);
                self.leave_to_value(if *exchange {
                    PcWrite::Arm
                } else {
                    PcWrite::Thumb
                });
            }
            Op::System(_) | Op::Raise => {
                self.serve(site);
                return Class::Helper;
            }
            Op::Callout(flow) => {
                self.serve(site);
                return match flow {
                    CalloutFlow::Falls => Class::Callout,
                    CalloutFlow::Ends => Class::Exit,
                };
            }
            op => unreachable!("the driver or an earlier group emits {op:?}"),
        }
        Class::Native
    }

    fn stub(&mut self, stub: Stub) {
        match stub {
            Stub::Budget {
                entry,
                instructions,
                start,
            } => {
                self.asm.bind(entry);
                self.asm.arith_imm(Arith::Add, BUDGET, instructions);
                self.load_target(start);
                self.asm.jmp(self.exit);
            }
            Stub::Service {
                entry,
                site,
                retry,
                resume,
            } => {
                self.asm.bind(entry);
                self.call_service(site);
                self.reload_after_service(retry, resume);
            }
        }
    }

    /// Loads a jump target into RAX.
    fn load_target(&mut self, target: u64) {
        match u32::try_from(target) {
            Ok(address) => self.asm.mov_imm(Rm::Reg(RAX), address),
            Err(_) => self.asm.mov_imm_64(RAX, target),
        }
    }

    /// Has the runtime run the instruction, which goes on afterwards.
    fn serve(&mut self, site: u32) {
        self.call_service(site);
        self.lose_copies();
    }

    /// Calls the runtime. The reply is in EAX; an exit does not return.
    fn call_service(&mut self, site: u32) {
        self.asm.mov_imm(Rm::Reg(RDX), site);
        self.asm
            .call_indirect(state(A32NativeState::SERVICE_THUNK_OFFSET));
    }

    /// Goes on at the guest address in EAX, with the T bit in bit 0.
    fn leave_to_register(&mut self) {
        jumps::jump_near(&mut self.asm, self.miss);
    }

    /// The code at [`Self::miss`], for a target that another one has replaced
    /// in the first part of the jump cache.
    fn find_target(&mut self) {
        let unknown = self.asm.new_label();
        self.asm.bind(self.miss);
        jumps::jump_far(&mut self.asm, unknown);
        self.asm.bind(unknown);
        self.call_service(A32_SITE_FIND);
    }

    /// Goes on at the value in EAX, which `write` turns into an address.
    fn leave_to_value(&mut self, write: PcWrite) {
        match write {
            PcWrite::Interwork => {}
            PcWrite::Arm => self.asm.arith_imm(Arith::And, Rm::Reg(RAX), !3),
            PcWrite::Thumb => self.asm.arith_imm(Arith::Or, Rm::Reg(RAX), 1),
            PcWrite::Return => return self.exception_return(),
        }
        self.leave_to_register();
    }

    /// Copies `value` to a host register without changing EFLAGS.
    fn load_value(&mut self, rd: Reg, value: Value) {
        match value {
            Value::Reg(register) => self.asm.mov(rd, guest(register)),
            Value::Const(constant) => self.asm.mov_imm(Rm::Reg(rd), constant),
        }
    }

    /// Stores the live ones of N and Z from SF and ZF.
    fn store_nz(&mut self, live: u8) {
        if live & flags::N != 0 {
            self.asm.setcc(Cond::Sign, N);
        }
        if live & flags::Z != 0 {
            self.asm.setcc(Cond::Equal, Z);
        }
    }

    /// Records that EFLAGS hold guest flags at this position.
    fn keep_host_flags(&mut self, kind: HostFlags) {
        self.host_flags = Some((kind, self.asm.position()));
    }

    /// Sets Q if the condition holds. Uses ECX.
    fn set_saturated_if(&mut self, condition: Cond) {
        self.asm.setcc(condition, Rm::Reg(RCX));
        self.asm.arith_store_8(Arith::Or, SATURATED, RCX);
    }
}

fn store_guest_registers(asm: &mut Assembler) {
    for (register, host) in GUEST.iter().enumerate() {
        if let Some(host) = host {
            asm.store(state(A32NativeState::R_OFFSET + 4 * register as u32), *host);
        }
    }
}

fn load_guest_registers(asm: &mut Assembler) {
    for (register, host) in GUEST.iter().enumerate() {
        if let Some(host) = host {
            asm.mov(*host, state(A32NativeState::R_OFFSET + 4 * register as u32));
        }
    }
}

/// Adds the exceptions in MXCSR to those the guest will find in its FPSCR.
/// Uses ECX.
fn collect_exceptions(asm: &mut Assembler) {
    const CURRENT: Rm = state(A32NativeState::THUNK_RETURN_OFFSET);
    const RAISED: Rm = state(A32NativeState::FP_RAISED_OFFSET);
    asm.store_mxcsr(CURRENT);
    // IE is in the position of IOC. ZE, OE, UE and PE are one above DZC,
    // OFC, UFC and IXC. The guest does not report the subnormal operands
    // that DE records.
    asm.mov(RCX, CURRENT);
    asm.arith_imm(Arith::And, Rm::Reg(RCX), 1);
    asm.arith_store(Arith::Or, RAISED, RCX);
    asm.mov(RCX, CURRENT);
    asm.shift_imm(ShiftOp::Shr, Rm::Reg(RCX), 1);
    asm.arith_imm(Arith::And, Rm::Reg(RCX), 0x1e);
    asm.arith_store(Arith::Or, RAISED, RCX);
}

/// Exchanges the control bits of MXCSR for those in `control` if the guest and
/// the host use different ones, and keeps the raised exceptions. Uses ECX.
fn switch_mxcsr(asm: &mut Assembler, control: Rm) {
    const SWITCHED: Rm = state(A32NativeState::THUNK_RETURN_OFFSET);
    let same = asm.new_label();
    asm.mov(RCX, GUEST_MXCSR);
    asm.arith(Arith::Cmp, RCX, HOST_MXCSR);
    asm.jcc(Cond::Equal, same);
    asm.store_mxcsr(SWITCHED);
    asm.mov(RCX, SWITCHED);
    asm.arith_imm(Arith::And, Rm::Reg(RCX), MXCSR_FLAGS);
    asm.arith(Arith::Or, RCX, control);
    asm.store(SWITCHED, RCX);
    asm.load_mxcsr(SWITCHED);
    asm.bind(same);
}

/// Emits the entry, exit and service code. All of it follows the System V
/// convention, also on Windows, where the runtime declares it. The service
/// code leaves the raised exceptions in MXCSR.
pub(super) fn compile_runtime() -> RuntimeCode {
    const SAVED: [Reg; 6] = [RBX, RBP, R12, R13, R14, R15];
    let mut asm = Assembler::default();
    let restore_host = asm.new_label();

    let enter = asm.position();
    for register in SAVED {
        asm.push(register);
    }
    // Region code runs with the stack aligned to 16 bytes.
    asm.arith_imm_64(Arith::Sub, Rm::Reg(RSP), 8);
    asm.mov_64(STATE, Rm::Reg(RDI));
    asm.mov_64(RAX, Rm::Reg(RSI));
    asm.store_mxcsr(HOST_MXCSR);
    asm.arith_imm(Arith::And, HOST_MXCSR, !MXCSR_FLAGS);
    asm.load_mxcsr(GUEST_MXCSR);
    load_guest_registers(&mut asm);
    asm.jmp_indirect(Rm::Reg(RAX));

    let exit = asm.position();
    asm.store(state(A32NativeState::EXIT_PC_OFFSET), RAX);
    asm.shift_imm_64(ShiftOp::Shr, Rm::Reg(RAX), 32);
    asm.store(state(A32NativeState::EXIT_IT_OFFSET), RAX);
    store_guest_registers(&mut asm);
    collect_exceptions(&mut asm);
    asm.load_mxcsr(HOST_MXCSR);
    asm.bind(restore_host);
    asm.arith_imm_64(Arith::Add, Rm::Reg(RSP), 8);
    for register in SAVED.into_iter().rev() {
        asm.pop(register);
    }
    asm.ret();

    let service = asm.position();
    let service_label = asm.new_label();
    asm.bind(service_label);
    let resume = asm.new_label();
    store_guest_registers(&mut asm);
    switch_mxcsr(&mut asm, HOST_MXCSR);
    asm.mov_64(RDI, Rm::Reg(STATE));
    asm.mov(RSI, Rm::Reg(RDX));
    asm.mov_64(RDX, Rm::Reg(RAX));
    // The return address of the caller misaligned the stack.
    asm.arith_imm_64(Arith::Sub, Rm::Reg(RSP), 8);
    asm.call_indirect(state(A32NativeState::SERVICE_OFFSET));
    asm.arith_imm_64(Arith::Add, Rm::Reg(RSP), 8);
    asm.test(Rm::Reg(RAX), RAX);
    asm.jcc(Cond::NotEqual, resume);
    asm.arith_imm_64(Arith::Add, Rm::Reg(RSP), 8);
    asm.jmp(restore_host);
    asm.bind(resume);
    switch_mxcsr(&mut asm, GUEST_MXCSR);
    load_guest_registers(&mut asm);
    let jump = asm.new_label();
    asm.arith_imm(Arith::Cmp, Rm::Reg(RAX), A32_SERVICE_JUMP);
    asm.jcc(Cond::Equal, jump);
    asm.ret();
    asm.bind(jump);
    asm.arith_imm_64(Arith::Add, Rm::Reg(RSP), 8);
    asm.jmp_indirect(state(A32NativeState::JUMP_CODE_OFFSET));

    let modes = modes::compile_modes(&mut asm, service_label);
    RuntimeCode {
        code: asm.finish(),
        enter,
        exit,
        service,
        modes,
    }
}
