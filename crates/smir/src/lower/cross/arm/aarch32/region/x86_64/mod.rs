//! x86-64 host code for AArch32 regions.
//!
//! Eleven guest registers live in host registers and R8-R11 in the state
//! block. Loops [exchange](super::placement) some of these places. The
//! condition [flags] are bytes of the state block. The code stores them only
//! where something reads them there.
//!
//! The extension registers are in memory, and XMM8-XMM15 have
//! [copies](copies) of some.
//!
//! The code needs SSE4.2, which the host check covers. It uses FMA, F16C,
//! AVX2, AES-NI and PCLMULQDQ where the host has them. Instructions of SSE4.2
//! replace them elsewhere, see
//! [`older_hosts`](crate::lower::x86_64::older_hosts).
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
mod crossings;
mod crypto;
mod estimate;
mod exceptions;
mod flags;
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
mod page_loops;
mod product;
mod recent_pages;
mod rounding;
mod saturate;
mod scalar;
mod select;
mod shift;
mod simd;
mod sse;
mod structures;
mod sync;
mod system;
mod vector;

use super::calls::{Flow, HostCalls};
use super::copies::{Access, BlockCopies, HostCopies};
use super::copy_state::{Store, Transition};
use super::effects::Registers;
use super::emit::{FloatControl, HostEmitter, Label, LiveFlags, Route, RuntimeUse};
use super::fast_copy::Refusals;
use super::flag_sources::FlagSources;
use super::op::{CalloutFlow, Exclusive, Insn, Op, PcWrite, Value, flags::ALL as ALL_FLAGS};
use super::page_loops::{AddressCosts, PageLoop};
use super::placement::{Exchange, Exchanges};
use super::recent_pages::Lookup;
use super::simd::SimdOp;
use super::windows::Window;
use super::{Class, RegionConfig, RuntimeCode};
use crate::abi::aarch32::region::{A32_SERVICE_JUMP, A32_SITE_FIND, A32JumpTable, A32NativeState};
use asm::{
    Arith, Assembler, Cond, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX,
    RSI, RSP, Reg, Rm, ShiftOp, mem,
};
use copies::Copies;
use crossings::{Crossing, Lookups};
use exceptions::MXCSR_FLAGS;
use flags::{C, HostFlags, N, V, Z};
use memory::window_field;
use page_loops::ShortBudget;
use rax_core::extensions::x86_64::{self as extensions, Extensions};
use rax_model_arm::decoder::Condition;
use recent_pages::OtherPage;

pub(super) use exceptions::take_exceptions;

/// Points to the [`A32NativeState`].
const STATE: Reg = RBP;

/// Host registers of R0-R14 outside of loops. Those without one are in the state block. A
/// loop can [exchange](super::placement) some.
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

/// The place of a guest register in the state block.
const fn slot(register: u8) -> Rm {
    state(A32NativeState::R_OFFSET + 4 * register as u32)
}

/// Where the guest registers are at a point of the code between two instructions.
#[derive(Clone, Copy, Debug)]
struct Places {
    /// Those without a host register are in the state block.
    hosts: [Option<Reg>; 15],
    /// How this differs from [`GUEST`].
    exchanges: Exchanges,
}

impl Places {
    fn new(exchanges: Exchanges) -> Self {
        let mut hosts = GUEST;
        for exchange in exchanges.iter() {
            hosts.swap(exchange.loaded.into(), exchange.stored.into());
        }
        Places { hosts, exchanges }
    }

    fn of(&self, register: u8) -> Rm {
        match self.hosts[usize::from(register)] {
            Some(host) => Rm::Reg(host),
            None => slot(register),
        }
    }
}

/// Code placed after the region.
enum Stub {
    /// Returns the charge and leaves with the block unexecuted.
    Budget {
        entry: Label,
        instructions: u32,
        start: u64,
        stores: Vec<Store>,
        flags: FlagSources,
        places: Places,
    },
    /// Calls the runtime with the address in EAX.
    Service {
        entry: Label,
        stores: Vec<Store>,
        /// Another entry, for code with no copies ahead of the memory.
        settled: Option<Label>,
        flags: FlagSources,
        places: Places,
        site: u32,
        retry: Label,
        resume: Label,
    },
    /// Changes the copies on the way to another place.
    Jump {
        entry: Label,
        target: Label,
        transition: Transition,
    },
    /// Takes the return address of a host call from the stack.
    Called {
        entry: Label,
        target: Goal,
    },
    ShortBudget(ShortBudget),
    Crossing(Crossing),
    OtherPage(OtherPage),
}

enum Goal {
    Label(Label),
    Code(Rm),
}

/// Optional extensions of the host. Other instructions replace those that it lacks.
#[derive(Clone, Copy, Debug, Default)]
struct HostFeatures {
    /// FMA, F16C and AVX2.
    modern: bool,
    aes: bool,
    pclmulqdq: bool,
}

impl HostFeatures {
    /// Those that code for `config` can use.
    fn of(config: &RegionConfig) -> Self {
        if config.baseline_host {
            return HostFeatures::default();
        }
        let host = extensions::host();
        HostFeatures {
            modern: host.contains(Extensions::FMA | Extensions::F16C | Extensions::AVX2),
            aes: host.contains(Extensions::AES),
            pclmulqdq: host.contains(Extensions::PCLMULQDQ),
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
    stubs: Vec<Stub>,
    lookups: Lookups,
    exit: Label,
    /// Asks the runtime for the block at the address in EAX.
    miss: Label,
    /// The guest flags in EFLAGS, valid at this code position only.
    host_flags: Option<(HostFlags, usize)>,
    /// Where the guest flags are that memory does not have.
    flags: FlagSources,
    /// The singles of a vector operation are halves that the code widened.
    widened: bool,
    /// Code at this point runs after the code before it.
    falls_through: bool,
    copies: Copies,
    /// The number of labels in front of the code for which RCX has the vector
    /// pointer.
    pointer_since: Option<usize>,
    /// Where the current instruction leaves its special cases to the runtime
    /// once no copies are ahead of the memory.
    settled_special: Option<Label>,
    route: Route,
    /// The number for the service call of the current instruction.
    site: u32,
    /// What the current instruction does if it branches.
    flow: Flow,
    places: Places,
}

/// The emitted code uses SSE4.2. An operating system that runs 64-bit
/// processes saves the XMM registers.
pub(super) fn supported() -> bool {
    let sse42 = Extensions::SSSE3 | Extensions::SSE41 | Extensions::SSE42;
    extensions::host().contains(sse42)
}

impl HostEmitter for Emitter {
    const COPIES: HostCopies = copies::HOST;
    /// The host addresses are in memory. The accesses of an iteration would wait
    /// for the new address, which no number of sums makes up for.
    const ADDRESS_COSTS: AddressCosts = AddressCosts {
        last_sum: 1,
        step: u32::MAX,
    };
    const HOST_CALLS: HostCalls = HostCalls::Recursive;
    /// Guests of the other architectures lose with them below Rosetta. No host
    /// processor of this kind was measured.
    const EXPECTS_DISTANCES: bool = false;
    const DELAYS_FLAGS: bool = true;

    const REGISTERS_IN_MEMORY: Registers = 0x0f00;

    fn new(config: &RegionConfig) -> Self {
        let mut asm = Assembler::new(&HostFeatures::of(config));
        let exit = asm.new_label();
        let miss = asm.new_label();
        Emitter {
            asm,
            config: *config,
            stubs: Vec::new(),
            lookups: Lookups::default(),
            exit,
            miss,
            host_flags: None,
            flags: FlagSources::default(),
            widened: false,
            falls_through: false,
            copies: Copies::new(),
            pointer_since: None,
            settled_special: None,
            route: Route::default(),
            site: 0,
            flow: Flow::Jump,
            places: Places::new(Exchanges::default()),
        }
    }

    fn set_exchanges(&mut self, exchanges: Exchanges) {
        self.places = Places::new(exchanges);
    }

    fn exchange_registers(&mut self, exchanges: Exchanges) {
        if self.places.exchanges == exchanges {
            return;
        }
        self.return_registers();
        self.places = Places::new(exchanges);
        self.take_registers();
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
        let stores = self.copies.ahead();
        self.stubs.push(Stub::Budget {
            entry,
            instructions,
            start,
            stores,
            flags: self.flags,
            places: self.places,
        });
    }

    fn charge(&mut self, instructions: u32) {
        self.asm.arith_imm(Arith::Sub, BUDGET, instructions);
    }

    fn refund(&mut self, instructions: u32) {
        self.asm.arith_imm(Arith::Add, BUDGET, instructions);
    }

    fn jump(&mut self, label: Label) {
        let label = self.provide_copies(label);
        self.asm.jmp(label);
        self.falls_through = false;
    }

    fn jump_if(&mut self, condition: Condition, label: Label) {
        let mut target = label;
        // The loads and stores leave EFLAGS alone, as does the branch.
        self.keep_flags_over(|emitter| target = emitter.provide_copies_aside(label));
        let condition = self.host_condition(condition);
        self.keep_flags_over(|emitter| match condition {
            Some(condition) => emitter.asm.jcc(condition, target),
            None => emitter.asm.jmp(target),
        });
    }

    fn jump_if_register(&mut self, rn: u8, nonzero: bool, label: Label) {
        let label = self.provide_copies_aside(label);
        self.asm.arith_imm(Arith::Cmp, self.guest(rn), 0);
        let condition = if nonzero { Cond::NotEqual } else { Cond::Equal };
        self.asm.jcc(condition, label);
    }

    fn leave(&mut self, target: u64) {
        self.leave_to_constant(target, Flow::Jump);
    }

    fn call(&mut self, label: Label) {
        let target = self.provide_copies(label);
        let entry = self.asm.new_label();
        self.asm.call(entry);
        self.stubs.push(Stub::Called {
            entry,
            target: Goal::Label(target),
        });
        self.falls_through = false;
    }

    fn leave_to_function(&mut self, target: u64) {
        self.leave_to_constant(target, Flow::Call);
    }

    fn set_flow(&mut self, flow: Flow) {
        self.flow = flow;
    }

    fn needs_entry(&self, label: Label) -> bool {
        self.copies.relies_on_copies(label)
    }

    fn arrive_from_outside(&mut self) {
        self.copies.start_over();
    }

    fn register_accesses(&mut self) -> Vec<Access> {
        self.take_accesses()
    }

    fn set_flag_sources(&mut self, sources: FlagSources) {
        self.flags = sources;
    }

    fn store_flags(&mut self, flags: u8) {
        self.store_missing_flags(flags);
    }

    fn set_route(&mut self, route: Route) {
        self.route = route;
    }

    fn open_window(&mut self, window: &Window, lookup: Lookup, miss: Label) {
        let miss = self.provide_no_copies(miss);
        self.translate_window(window, lookup, miss);
    }

    fn guard(&mut self, page_loop: &PageLoop, refusals: &Refusals) {
        self.translate_streams(page_loop, refusals);
    }

    fn enter_iteration(&mut self, instructions: u32, end: Label) {
        let end = self.provide_copies_aside(end);
        self.charge(instructions);
        self.asm.jcc(Cond::Sign, end);
    }

    fn enter_round(&mut self, instructions: u32, round: Label) {
        let round = self.provide_copies_aside(round);
        self.refund(instructions);
        self.asm.jcc(Cond::NoSign, round);
    }

    fn move_host_address(&mut self, slot: usize, step: i32) {
        self.asm.arith_imm_64(Arith::Add, window_field(slot), step);
    }

    fn leave_loop(&mut self, refund: u32) {
        self.return_reserved_budget(refund);
    }

    fn set_wait(&mut self, iterations: u32) {
        let field = state(A32NativeState::SLOW_ITERATIONS_OFFSET);
        self.asm.mov_imm(field, iterations);
    }

    fn wait(&mut self, guard: Label) {
        let guard = self.provide_copies_aside(guard);
        let field = state(A32NativeState::SLOW_ITERATIONS_OFFSET);
        self.asm.arith_imm(Arith::Sub, field, 1);
        self.asm.jcc(Cond::Sign, guard);
    }

    fn set_register(&mut self, rd: u8, value: u32) {
        self.asm.mov_imm(self.guest(rd), value);
    }

    fn instruction(&mut self, insn: &Insn, site: u32, live: LiveFlags) -> Class {
        self.site = site;
        if insn.op.is_control() {
            self.settle_all();
        }
        self.store_missing_flags(alu::flags_from_memory(&insn.op));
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

    fn cost_of_select(&self, op: &Op) -> Option<u32> {
        self.instructions_of_select(op)
    }

    fn select(&mut self, insn: &Insn, condition: Condition) {
        self.select_result(insn, condition);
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
        self.emit_lookups();
        self.find_target();
        self.asm.bind(self.exit);
        self.asm.jmp_indirect(state(A32NativeState::EXIT_OFFSET));
        self.asm.finish()
    }
}

impl Emitter {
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
                self.asm.store(self.guest(*rd), RAX);
            }
            Op::WriteThreadId { rt, which } => {
                self.asm.mov(RAX, self.guest(*rt));
                self.asm.store(state(which.state_offset()), RAX);
            }
            Op::ReadSystemControl { rd } => {
                self.asm
                    .mov(RAX, state(A32NativeState::SYSTEM_CONTROL_OFFSET));
                self.asm.store(self.guest(*rd), RAX);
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
                    self.asm.mov_imm(self.guest(14), *link);
                }
                self.leave_to_value(*write);
            }
            Op::BranchLinkSuffix {
                offset,
                link,
                exchange,
            } => {
                self.asm.mov(RAX, self.guest(14));
                self.asm.arith_imm(Arith::Add, Rm::Reg(RAX), *offset);
                self.asm.mov_imm(self.guest(14), *link);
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
        self.host_flags = None;
        match stub {
            Stub::Budget {
                entry,
                instructions,
                start,
                stores,
                flags,
                places,
            } => {
                self.places = places;
                self.asm.bind(entry);
                self.change_copies(&stores.into());
                self.flags = flags;
                self.store_missing_flags(ALL_FLAGS);
                self.return_registers();
                self.refund(instructions);
                self.load_target(start);
                self.asm.jmp(self.exit);
            }
            Stub::Service {
                entry,
                stores,
                settled,
                flags,
                places,
                site,
                retry,
                resume,
            } => {
                self.places = places;
                self.asm.bind(entry);
                self.change_copies(&stores.into());
                if let Some(settled) = settled {
                    self.asm.bind(settled);
                }
                self.flags = flags;
                self.store_missing_flags(ALL_FLAGS);
                self.call_service(site);
                self.reload_after_service(retry, resume);
            }
            Stub::Jump {
                entry,
                target,
                transition,
            } => {
                self.asm.bind(entry);
                self.change_copies(&transition);
                self.asm.jmp(target);
            }
            Stub::Called { entry, target } => {
                self.asm.bind(entry);
                self.asm.arith_imm_64(Arith::Add, Rm::Reg(RSP), 8);
                match target {
                    Goal::Label(label) => self.asm.jmp(label),
                    Goal::Code(code) => self.asm.jmp_indirect(code),
                }
            }
            Stub::ShortBudget(short) => self.count_with_short_budget(short),
            Stub::Crossing(crossing) => self.cross(crossing),
            Stub::OtherPage(other) => self.change_page(other),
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
        self.settle_all();
        self.store_missing_flags(ALL_FLAGS);
        self.call_service(site);
        self.lose_copies();
    }

    /// Calls the runtime. The reply is in EAX; an exit does not return.
    fn call_service(&mut self, site: u32) {
        self.return_registers();
        self.call_runtime(site);
        self.take_registers();
    }

    /// The same where the guest registers are in the places that [`GUEST`] says.
    fn call_runtime(&mut self, site: u32) {
        self.asm.mov_imm(Rm::Reg(RDX), site);
        self.asm
            .call_indirect(state(A32NativeState::SERVICE_THUNK_OFFSET));
    }

    /// Moves the guest registers from the places that [`GUEST`] says to the current ones.
    /// Changes no other register and no flag.
    fn take_registers(&mut self) {
        for Exchange { loaded, stored } in self.places.exchanges.iter() {
            if let Some(host) = GUEST[usize::from(stored)] {
                self.asm.store(slot(stored), host);
                self.asm.mov(host, slot(loaded));
            }
        }
    }

    /// Moves them back.
    fn return_registers(&mut self) {
        for Exchange { loaded, stored } in self.places.exchanges.iter() {
            if let Some(host) = GUEST[usize::from(stored)] {
                self.asm.store(slot(loaded), host);
                self.asm.mov(host, slot(stored));
            }
        }
    }

    /// The location of a guest register between instructions.
    fn guest(&self, register: u8) -> Rm {
        self.places.of(register)
    }

    /// Goes on at the guest address in EAX, with the T bit in bit 0.
    fn leave_to_register(&mut self) {
        self.return_registers();
        let code = jumps::find_near(&mut self.asm, self.miss);
        self.leave_to_entry(code, self.flow);
    }

    fn leave_to_constant(&mut self, target: u64, flow: Flow) {
        self.settle_all();
        self.return_registers();
        let slot = A32JumpTable::index(target as u32) as u32 * 16;
        self.asm
            .mov_64(RCX, state(A32NativeState::JUMP_TABLE_OFFSET));
        self.load_target(target);
        self.asm.cmp_mem_64(mem(RCX, slot), RAX);
        self.asm.jcc(Cond::NotEqual, self.miss);
        self.leave_to_entry(mem(RCX, slot + 8), flow);
    }

    fn leave_to_entry(&mut self, code: Rm, flow: Flow) {
        match flow {
            Flow::Jump => self.asm.jmp_indirect(code),
            Flow::Return => {
                self.asm.push_value(code);
                self.asm.ret();
            }
            Flow::Call => {
                let entry = self.asm.new_label();
                self.asm.call(entry);
                self.stubs.push(Stub::Called {
                    entry,
                    target: Goal::Code(code),
                });
            }
        }
        self.falls_through = false;
    }

    /// The code at [`Self::miss`], for a target that another one has replaced
    /// in the first part of the jump cache.
    fn find_target(&mut self) {
        let unknown = self.asm.new_label();
        self.asm.bind(self.miss);
        jumps::jump_far(&mut self.asm, unknown);
        self.asm.bind(unknown);
        self.call_runtime(A32_SITE_FIND);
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

    /// Where an instruction can compute its result for `rd`: in the register of
    /// `rd`, or in EAX if that is in memory or the instruction reads it again
    /// after the first write, as one of the `later` operands.
    fn result_register(&self, rd: u8, later: &[u8]) -> Reg {
        match self.guest(rd) {
            Rm::Reg(host) if !later.contains(&rd) => host,
            _ => RAX,
        }
    }

    /// Copies `value` to a host register without changing EFLAGS.
    fn load_value(&mut self, rd: Reg, value: Value) {
        match value {
            Value::Reg(register) => self.asm.mov(rd, self.guest(register)),
            Value::Const(constant) => self.asm.mov_imm(Rm::Reg(rd), constant),
        }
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
    let load_crossing = crossings::compile_copy(&mut asm, false);
    let store_crossing = crossings::compile_copy(&mut asm, true);
    RuntimeCode {
        code: asm.finish(),
        enter,
        exit,
        service,
        load_crossing,
        store_crossing,
        modes,
    }
}
