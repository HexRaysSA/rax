//! AArch64 host code for AArch32 regions.
//!
//! R0-R14 live in W0-W14 and the condition flags in the host NZCV for the
//! whole region, so most instructions map to one host instruction. Checks
//! that the guest does not have (budget, translation, chaining) use only
//! instructions that keep NZCV.

mod alu;
mod asm;
mod byte_order;
mod copies;
mod crossings;
mod distances;
mod exceptions;
mod jumps;
mod media;
mod memory;
mod modes;
mod multiply;
mod page_loops;
mod recent_pages;
mod scalar;
mod select;
mod simd;
mod sync;
mod system;
mod vector;
mod vfp11;

use super::calls::{Flow, HostCalls};
use super::copies::{Access, BlockCopies, HostCopies};
use super::copy_state::{Store, Transition};
use super::emit::{FloatControl, HostEmitter, Label, LiveFlags, Route, RuntimeUse};
use super::fast_copy::Refusals;
use super::op::{CalloutFlow, Exclusive, Insn, Op};
use super::page_loops::{AddressCosts, PageLoop};
use super::recent_pages::Lookup;
use super::simd::SimdOp;
use super::windows::Window;
use super::{Class, RegionConfig, RuntimeCode};
use crate::abi::aarch32::region::{
    A32_SERVICE_JUMP, A32_SITE_FIND, A32_WINDOWS, A32JumpTable, A32NativeState,
};
use crate::lower::aarch64::Replacements;
use asm::{
    AddImmediate, Assembler, Pair, Reg, SP, Shift, Shifted, System, Transfer, ZR, add_immediate,
};
use copies::Copies;
use crossings::{Crossing, Lookups};
use distances::OtherDistance;
use page_loops::ShortBudget;
use rax_core::extensions::aarch64::{self as extensions, Extensions};
use rax_model_arm::decoder::Condition;
use recent_pages::OtherPage;

pub(super) use exceptions::take_exceptions;

/// Scratch registers, free between instructions.
const T0: Reg = 15;
/// The address of an access, or the jump target when the region ends.
const T1: Reg = 16;
const T2: Reg = 17;
const T3: Reg = 25;
const T4: Reg = 26;
const T5: Reg = 27;
/// Points to the [`A32NativeState`].
const STATE: Reg = 19;
const BUDGET: Reg = 20;
const READ_TABLE: Reg = 21;
const WRITE_TABLE: Reg = 22;
/// Points to D0.
const VECTOR: Reg = 23;
const JUMP_TABLE: Reg = 24;
/// The host addresses of the open windows. A service call changes X30.
const WINDOWS: [Reg; A32_WINDOWS] = [28, 30, 29];

/// Out-of-line code distance after which stubs have to be placed. The
/// budget check reaches 32 KiB, and one block stays far below the rest.
const STUB_DISTANCE: usize = 12 << 10;
/// The same for code with [`Replacements`], of which a block has up to 32.
const SHORT_STUB_DISTANCE: usize = 6 << 10;
const _: () = assert!(SHORT_STUB_DISTANCE + 32 * 4 * Replacements::LONGEST <= 20 << 10);

/// Code placed after the block that needs it.
enum Stub {
    /// Returns the charge and leaves with the block unexecuted.
    Budget {
        entry: Label,
        instructions: u32,
        start: u64,
        stores: Vec<Store>,
    },
    /// Calls the runtime with the address in [`T1`].
    Service {
        entry: Label,
        site: u32,
        retry: Label,
        resume: Label,
        /// The code at the labels runs with the Advanced SIMD control bits.
        standard_fp: bool,
        stores: Vec<Store>,
    },
    /// Changes the copies on the way to another place, or extends the reach of
    /// a branch.
    Jump {
        entry: Label,
        target: Label,
        transition: Transition,
    },
    ShortBudget(ShortBudget),
    /// Looks for the target in [`T1`] of a call in the second part of the jump
    /// cache.
    FarCall {
        entry: Label,
        call: Label,
    },
    OtherDistance(OtherDistance),
    Crossing(Crossing),
    OtherPage(OtherPage),
}

/// Optional instructions that code can have. Without them, the runtime executes the
/// guest instruction, or the code is longer.
#[derive(Clone, Copy, Debug)]
struct HostFeatures {
    flagm: bool,
    /// Arithmetic with half precision, on the host or with its [`Replacements`].
    fp16: bool,
    /// Products of halves in single precision, also with both.
    fhm: bool,
    /// Other operations with Brain numbers than BFMLALB and BFMLALT.
    bf16: bool,
    lse: bool,
}

impl HostFeatures {
    /// Those that code for `config` can use on a host with the extensions `host`.
    fn of(config: &RegionConfig, host: Extensions) -> Self {
        let has_plain_halves = config.fp.control & HALF_CONTROL == 0;
        HostFeatures {
            flagm: host.contains(Extensions::FLAGM),
            fp16: has_plain_halves || host.contains(Extensions::FP16),
            fhm: has_plain_halves || host.contains(Extensions::FHM),
            bf16: host.contains(Extensions::BF16),
            lse: host.contains(Extensions::LSE),
        }
    }
}

/// FPSCR.AHP and FPSCR.FZ16. The [`Replacements`] for half precision are for a guest
/// that has both clear.
const HALF_CONTROL: u32 = 1 << 26 | 1 << 19;

pub(super) struct Emitter {
    asm: Assembler,
    config: RegionConfig,
    stubs: Vec<Stub>,
    /// Position of the first instruction that refers to a pending stub.
    stubs_from: usize,
    stub_distance: usize,
    lookups: Lookups,
    exit: Label,
    /// Asks the runtime for the block at the address in [`T1`].
    miss: Label,
    /// The same for a [return](Flow::Return), if the region has one.
    return_miss: Option<Label>,
    features: HostFeatures,
    /// FPCR holds the control bits of Advanced SIMD arithmetic at this
    /// point of the code, and not those of the FPSCR.
    standard_fp: bool,
    /// The value of `standard_fp` for the code at each label that a jump or
    /// the driver has decided on.
    label_controls: Vec<Option<bool>>,
    /// Code at this point runs after the code before it.
    falls_through: bool,
    copies: Copies,
    route: Route,
    /// The number for the service call of the current instruction.
    site: u32,
    /// What the current instruction does if it branches.
    flow: Flow,
}

/// Every AArch64 host runs regions.
pub(super) fn supported() -> bool {
    true
}

impl HostEmitter for Emitter {
    const COPIES: HostCopies = copies::HOST;
    /// A load or store can add a register.
    const ADDRESS_COSTS: AddressCosts = AddressCosts {
        last_sum: 0,
        step: 1,
    };
    const HOST_CALLS: HostCalls = HostCalls::All;
    const EXPECTS_DISTANCES: bool = true;
    const DELAYS_FLAGS: bool = false;

    fn new(config: &RegionConfig) -> Self {
        let host = if config.baseline_host {
            Extensions::NONE
        } else {
            extensions::host()
        };
        let replacements = Replacements::without(host);
        let mut asm = Assembler::with(replacements);
        let exit = asm.new_label();
        let miss = asm.new_label();
        Emitter {
            asm,
            config: *config,
            stubs: Vec::new(),
            stubs_from: 0,
            stub_distance: if replacements.are_empty() {
                STUB_DISTANCE
            } else {
                SHORT_STUB_DISTANCE
            },
            lookups: Lookups::default(),
            exit,
            miss,
            return_miss: None,
            features: HostFeatures::of(config, host),
            standard_fp: false,
            label_controls: Vec::new(),
            falls_through: false,
            copies: Copies::new(),
            route: Route::default(),
            site: 0,
            flow: Flow::Jump,
        }
    }

    fn new_label(&mut self) -> Label {
        self.asm.new_label()
    }

    fn new_block_label(&mut self, control: FloatControl, copies: BlockCopies) -> Label {
        let label = self.asm.new_label();
        *self.label_control(label) = Some(control == FloatControl::Standard);
        self.copies.plan(label, copies);
        label
    }

    fn bind(&mut self, label: Label) {
        if !self.falls_through {
            self.standard_fp = self.label_control(label).unwrap_or(false);
        }
        self.switch_control_for(label);
        self.arrive_at_label(label, self.falls_through);
        self.falls_through = true;
        self.asm.bind(label);
    }

    fn position(&self) -> usize {
        self.asm.position()
    }

    fn enter_block(&mut self, instructions: u32, reserve: u32, start: u64) {
        let entry = self.asm.new_label();
        self.charge(instructions);
        let left = if reserve == 0 {
            BUDGET
        } else {
            self.asm
                .add_immediate(AddImmediate::Sub, T0, BUDGET, reserve);
            T0
        };
        self.asm.tbnz(left, 31, entry);
        let stores = self.copies.ahead();
        self.push_stub(Stub::Budget {
            entry,
            instructions,
            start,
            stores,
        });
    }

    fn charge(&mut self, instructions: u32) {
        self.asm
            .add_immediate(AddImmediate::Sub, BUDGET, BUDGET, instructions);
    }

    fn refund(&mut self, instructions: u32) {
        self.asm
            .add_immediate(AddImmediate::Add, BUDGET, BUDGET, instructions);
    }

    fn jump(&mut self, label: Label) {
        let label = self.prepare_jump(label);
        self.asm.b(label);
        self.falls_through = false;
    }

    fn jump_if(&mut self, condition: Condition, label: Label) {
        let label = self.prepare_branch(label);
        self.asm.b_cond(condition, label);
    }

    fn needs_entry(&self, label: Label) -> bool {
        self.label_controls[label.0] == Some(true) || self.copies.relies_on_copies(label)
    }

    fn arrive_from_outside(&mut self) {
        self.standard_fp = false;
        self.copies.start_over();
    }

    fn register_accesses(&mut self) -> Vec<Access> {
        self.take_accesses()
    }

    fn jump_if_register(&mut self, rn: u8, nonzero: bool, label: Label) {
        let label = self.prepare_branch(label);
        if nonzero {
            self.asm.cbnz(rn, label);
        } else {
            self.asm.cbz(rn, label);
        }
    }

    fn leave(&mut self, target: u64) {
        self.leave_to_constant(target, Flow::Jump);
    }

    fn call(&mut self, label: Label) {
        let label = self.prepare_jump(label);
        self.asm.bl(label);
        self.falls_through = false;
    }

    fn leave_to_function(&mut self, target: u64) {
        self.leave_to_constant(target, Flow::Call);
    }

    fn set_flow(&mut self, flow: Flow) {
        self.flow = flow;
    }

    fn set_route(&mut self, route: Route) {
        self.route = route;
    }

    fn open_window(&mut self, window: &Window, lookup: Lookup, miss: Label) {
        self.translate_window(window, lookup, miss);
    }

    fn guard(&mut self, page_loop: &PageLoop, refusals: &Refusals) {
        self.translate_streams(page_loop, refusals);
    }

    fn enter_iteration(&mut self, instructions: u32, end: Label) {
        self.charge(instructions);
        let end = self.prepare_jump(end);
        let end = self.jump_stub(end);
        self.asm.tbnz(BUDGET, 31, end);
    }

    fn enter_round(&mut self, instructions: u32, round: Label) {
        self.refund(instructions);
        let round = self.prepare_branch(round);
        self.asm.tbz(BUDGET, 31, round);
    }

    fn move_host_address(&mut self, slot: usize, step: i32) {
        self.move_address(WINDOWS[slot], step);
    }

    fn leave_loop(&mut self, refund: u32) {
        self.return_reserved_budget(refund);
    }

    fn set_wait(&mut self, iterations: u32) {
        let register = if iterations == 0 {
            ZR
        } else {
            self.asm.constant(T0, iterations);
            T0
        };
        let offset = A32NativeState::SLOW_ITERATIONS_OFFSET;
        self.asm.transfer(Transfer::Str, register, STATE, offset);
    }

    fn wait(&mut self, guard: Label) {
        let offset = A32NativeState::SLOW_ITERATIONS_OFFSET;
        let guard = self.prepare_branch(guard);
        self.asm.transfer(Transfer::Ldr, T0, STATE, offset);
        self.asm.cbz(T0, guard);
        self.asm.add_immediate(AddImmediate::Sub, T0, T0, 1);
        self.asm.transfer(Transfer::Str, T0, STATE, offset);
    }

    fn set_register(&mut self, rd: u8, value: u32) {
        self.asm.constant(rd, value);
    }

    fn instruction(&mut self, insn: &Insn, site: u32, live: LiveFlags) -> Class {
        let live = live.all();
        self.site = site;
        if insn.op.is_control() {
            self.use_guest_fp();
            self.settle_all();
        }
        if let Some(class) = self
            .alu(insn, live)
            .or_else(|| self.multiply(insn, live))
            .or_else(|| self.media(insn))
            .or_else(|| self.memory(insn, site))
            .or_else(|| self.synchronization(insn, site))
            .or_else(|| self.simd(insn, site, live))
        {
            return class;
        }
        self.control(insn, site)
    }

    fn cost_of_select(&self, op: &Op) -> Option<u32> {
        Self::instructions_of_select(op)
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
        let (is_supported, is_checked) = match op {
            SimdOp::Scalar(scalar) if self.config.fp.vfp11 && scalar.is_floating() => {
                (vfp11::is_supported(scalar), true)
            }
            // The code checks whether the number is in range.
            SimdOp::Scalar(scalar) => (
                scalar::is_supported(scalar, &self.features),
                scalar.is_halfword_conversion(),
            ),
            SimdOp::Vector(vector) => (vector::is_supported(vector, &self.features), false),
            _ => (false, false),
        };
        match (is_supported, is_checked) {
            (false, _) => RuntimeUse::Always,
            (true, true) => RuntimeUse::Sometimes,
            (true, false) => RuntimeUse::Never,
        }
    }

    fn float_control(&self, op: &Op) -> Option<FloatControl> {
        let Op::Simd(op) = op else {
            return None;
        };
        if self.standard_control() == self.config.fp.control
            || self.runtime_use(op) == RuntimeUse::Always
        {
            return None;
        }
        match op {
            SimdOp::Scalar(scalar) if scalar.is_floating() => Some(FloatControl::Fpscr),
            SimdOp::Vector(vector) if vector.is_floating() => Some(FloatControl::Standard),
            _ => None,
        }
    }

    fn stubs_due(&self) -> bool {
        !self.stubs.is_empty() && self.asm.position() - self.stubs_from > self.stub_distance
    }

    fn flush_stubs(&mut self) {
        // TBZ and TBNZ lead to the short stubs, which so come first.
        let is_near = |stub: &Stub| match stub {
            Stub::Service { .. } | Stub::Crossing(_) | Stub::OtherPage(_) => false,
            _ => true,
        };
        let stubs = std::mem::take(&mut self.stubs).into_iter();
        let (near, far): (Vec<_>, Vec<_>) = stubs.partition(is_near);
        for stub in near.into_iter().chain(far) {
            self.stub(stub);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.flush_stubs();
        self.emit_lookups();
        self.find_target();
        self.asm.bind(self.exit);
        self.asm
            .transfer(Transfer::LdrX, T2, STATE, A32NativeState::EXIT_OFFSET);
        self.asm.br(T2);
        self.asm.finish()
    }
}

impl Emitter {
    /// Branches, status transfers and callouts.
    fn control(&mut self, insn: &Insn, site: u32) -> Class {
        match &insn.op {
            Op::Nop => {}
            // The other observers are host threads or this CPU's own code
            // fetch, which the runtime invalidates by page.
            Op::Barrier => self.asm.dmb(),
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
                self.asm
                    .transfer(Transfer::Ldr, *rd, STATE, which.state_offset());
            }
            Op::WriteThreadId { rt, which } => {
                self.asm
                    .transfer(Transfer::Str, *rt, STATE, which.state_offset());
            }
            Op::ReadSystemControl { rd } => {
                let offset = A32NativeState::SYSTEM_CONTROL_OFFSET;
                self.asm.transfer(Transfer::Ldr, *rd, STATE, offset);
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
                self.value(*target, T1);
                if let Some(link) = link {
                    self.asm.constant(14, *link);
                }
                self.leave_to_value(*write);
            }
            Op::BranchLinkSuffix {
                offset,
                link,
                exchange,
            } => {
                self.add_constant(T1, 14, *offset);
                self.asm.constant(14, *link);
                self.leave_to_value(if *exchange {
                    super::op::PcWrite::Arm
                } else {
                    super::op::PcWrite::Thumb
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

    fn push_stub(&mut self, stub: Stub) {
        if self.stubs.is_empty() {
            self.stubs_from = self.asm.position();
        }
        self.stubs.push(stub);
    }

    fn stub(&mut self, stub: Stub) {
        match stub {
            Stub::Budget {
                entry,
                instructions,
                start,
                stores,
            } => {
                self.asm.bind(entry);
                self.store_copies(&stores);
                self.refund(instructions);
                self.asm.constant_x(T1, start);
                self.asm.b(self.exit);
            }
            Stub::Service {
                entry,
                site,
                retry,
                resume,
                standard_fp,
                stores,
            } => {
                self.asm.bind(entry);
                self.store_copies(&stores);
                self.call_service(site);
                if standard_fp {
                    self.set_fp_control(self.standard_control());
                }
                self.reload_after_service(T2, retry, resume);
            }
            Stub::Jump {
                entry,
                target,
                transition,
            } => {
                self.asm.bind(entry);
                self.change_copies(&transition);
                self.asm.b(target);
            }
            Stub::ShortBudget(short) => self.count_with_short_budget(short),
            Stub::FarCall { entry, call } => self.call_far(entry, call),
            Stub::OtherDistance(other) => self.replace_distance(other),
            Stub::Crossing(crossing) => self.cross(crossing),
            Stub::OtherPage(other) => self.change_page(other),
        }
    }

    /// Whether the code at a label runs with the Advanced SIMD control bits,
    /// if that has been decided.
    fn label_control(&mut self, label: Label) -> &mut Option<bool> {
        if self.label_controls.len() <= label.0 {
            self.label_controls.resize(label.0 + 1, None);
        }
        &mut self.label_controls[label.0]
    }

    /// Switches FPCR to what the code at `label` expects. If that has not
    /// been decided, the code runs with FPCR as it is here.
    fn switch_control_for(&mut self, label: Label) {
        let current = self.standard_fp;
        if *self.label_control(label).get_or_insert(current) {
            self.use_standard_fp();
        } else {
            self.use_guest_fp();
        }
    }

    /// Emits what the code at `label` relies on, before a jump to it. The jump
    /// goes to the label that this returns.
    fn prepare_jump(&mut self, label: Label) -> Label {
        self.switch_control_for(label);
        self.provide_copies(label)
    }

    /// Like [`Self::prepare_jump`] for a jump that depends on a condition.
    fn prepare_branch(&mut self, label: Label) -> Label {
        self.switch_control_for(label);
        self.provide_copies_aside(label)
    }

    /// Decides that the code at `label`, which nothing else has jumped to
    /// under other control bits, runs with FPCR as it is here. It has no
    /// copies of extension registers. Jumps from here go to the label that this
    /// returns.
    fn expect_control(&mut self, label: Label) -> Label {
        let current = self.standard_fp;
        let control = *self.label_control(label).get_or_insert(current);
        debug_assert_eq!(control, current);
        self.provide_no_copies(label)
    }

    /// Places a label of a [`memory::Service`].
    fn bind_service(&mut self, label: Label) {
        self.copies.rely(label);
        self.asm.bind(label);
    }

    /// Has the runtime run the instruction, which goes on afterwards.
    fn serve(&mut self, site: u32) {
        self.settle_all();
        self.call_service(site);
        self.standard_fp = false;
        self.lose_copies();
    }

    /// The control bits of Advanced SIMD arithmetic (Arm
    /// StandardFPSCRValue): default NaNs, flush to zero, round to nearest.
    fn standard_control(&self) -> u32 {
        const AHP: u32 = 1 << 26;
        const DN: u32 = 1 << 25;
        const FZ: u32 = 1 << 24;
        const FZ16: u32 = 1 << 19;
        self.config.fp.control & (AHP | FZ16) | DN | FZ
    }

    /// Switches FPCR to the control bits of Advanced SIMD arithmetic.
    fn use_standard_fp(&mut self) {
        let standard = self.standard_control();
        if !self.standard_fp && standard != self.config.fp.control {
            self.set_fp_control(standard);
            self.standard_fp = true;
        }
    }

    /// Switches FPCR back to the control bits of the FPSCR.
    fn use_guest_fp(&mut self) {
        if self.standard_fp {
            self.set_fp_control(self.config.fp.control);
            self.standard_fp = false;
        }
    }

    fn set_fp_control(&mut self, control: u32) {
        self.asm.constant(T0, control);
        self.asm.msr(System::Fpcr, T0);
    }

    /// Calls the runtime. The reply is in [`T2`]; an exit does not return.
    /// FPCR holds the control bits of the FPSCR afterwards.
    fn call_service(&mut self, site: u32) {
        self.asm.constant(T2, site);
        self.asm.transfer(
            Transfer::LdrX,
            T0,
            STATE,
            A32NativeState::SERVICE_THUNK_OFFSET,
        );
        self.asm.blr(T0);
    }

    /// Goes on at a constant target.
    fn leave_to_constant(&mut self, target: u64, flow: Flow) {
        self.use_guest_fp();
        self.settle_all();
        let slot = A32JumpTable::index(target as u32) as u32 * 16;
        self.asm.constant_x(T1, target);
        self.asm.transfer(Transfer::LdrX, T0, JUMP_TABLE, slot);
        self.asm.transfer(Transfer::LdrX, T2, JUMP_TABLE, slot + 8);
        self.leave_to_entry(flow);
    }

    /// Goes on at the value in [`T1`], which `write` turns into an address.
    fn leave_to_value(&mut self, write: super::op::PcWrite) {
        use super::op::PcWrite;
        match write {
            PcWrite::Interwork => {}
            PcWrite::Arm => self.logical_constant(asm::LogicalImmediate::And, T1, T1, !3),
            PcWrite::Thumb => self.logical_constant(asm::LogicalImmediate::Orr, T1, T1, 1),
            PcWrite::Return => return self.exception_return(),
        }
        self.leave_to_target(self.flow);
    }

    /// A logical operation with a constant that has an immediate form.
    fn logical_constant(&mut self, op: asm::LogicalImmediate, rd: Reg, rn: Reg, value: u32) {
        self.asm.logical_constant(op, rd, rn, value);
    }

    /// The register that holds `value`, loading a constant into `scratch`.
    fn read(&mut self, value: super::op::Value, scratch: Reg) -> Reg {
        match value {
            super::op::Value::Reg(register) => register,
            super::op::Value::Const(constant) => {
                self.asm.constant(scratch, constant);
                scratch
            }
        }
    }

    /// Copies `value` to `rd`.
    fn value(&mut self, value: super::op::Value, rd: Reg) {
        match value {
            super::op::Value::Reg(register) => self.asm.mov(rd, register),
            super::op::Value::Const(constant) => self.asm.constant(rd, constant),
        }
    }

    /// `rd = rn + value`, without changing the flags. Uses [`T2`] when the
    /// constant has no immediate form.
    fn add_constant(&mut self, rd: Reg, rn: Reg, value: u32) {
        if value == 0 {
            if rd != rn {
                self.asm.mov(rd, rn);
            }
        } else if let Some(field) = add_immediate(value) {
            self.asm.add_immediate(AddImmediate::Add, rd, rn, field);
        } else if let Some(field) = add_immediate(value.wrapping_neg()) {
            self.asm.add_immediate(AddImmediate::Sub, rd, rn, field);
        } else {
            self.asm.constant(T2, value);
            self.asm.rrr(Shifted::Add, rd, rn, T2);
        }
    }
}

/// The host registers of R0-R14 are stored and loaded as pairs.
fn store_guest_registers(asm: &mut Assembler) {
    for register in (0..14).step_by(2) {
        asm.pair(
            Pair::Stp,
            register,
            register + 1,
            STATE,
            i32::from(register) * 4,
        );
    }
    asm.transfer(Transfer::Str, 14, STATE, 14 * 4);
}

fn load_guest_registers(asm: &mut Assembler) {
    for register in (0..14).step_by(2) {
        asm.pair(
            Pair::Ldp,
            register,
            register + 1,
            STATE,
            i32::from(register) * 4,
        );
    }
    asm.transfer(Transfer::Ldr, 14, STATE, 14 * 4);
}

/// Stores the flags and budget and restores the host control register. `a` and
/// `b` are free.
fn store_guest_status(asm: &mut Assembler, a: Reg, b: Reg) {
    asm.mrs(a, System::Nzcv);
    asm.transfer(Transfer::Str, a, STATE, A32NativeState::NZCV_OFFSET);
    asm.transfer(Transfer::Str, BUDGET, STATE, A32NativeState::BUDGET_OFFSET);
    switch_fp_control(asm, a, b, A32NativeState::HOST_FP_CONTROL_OFFSET);
}

/// Loads what [`store_guest_status`] stores and the table pointers, which
/// the runtime can exchange during a service call.
fn load_guest_status(asm: &mut Assembler, a: Reg, b: Reg) {
    asm.pair(
        Pair::LdpX,
        READ_TABLE,
        WRITE_TABLE,
        STATE,
        A32NativeState::READ_TABLE_OFFSET as i32,
    );
    asm.transfer(Transfer::LdrX, VECTOR, STATE, A32NativeState::VECTOR_OFFSET);
    asm.transfer(
        Transfer::LdrX,
        JUMP_TABLE,
        STATE,
        A32NativeState::JUMP_TABLE_OFFSET,
    );
    switch_fp_control(asm, a, b, A32NativeState::FP_CONTROL_OFFSET);
    asm.transfer(Transfer::Ldr, a, STATE, A32NativeState::NZCV_OFFSET);
    asm.msr(System::Nzcv, a);
    asm.transfer(Transfer::Ldr, BUDGET, STATE, A32NativeState::BUDGET_OFFSET);
}

/// Loads FPCR from the state if it differs, since writing it is slow.
fn switch_fp_control(asm: &mut Assembler, a: Reg, b: Reg, offset: u32) {
    let same = asm.new_label();
    asm.mrs(a, System::Fpcr);
    asm.transfer(Transfer::Ldr, b, STATE, offset);
    asm.rrr(Shifted::Eor, a, a, b);
    asm.cbz(a, same);
    asm.msr(System::Fpcr, b);
    asm.bind(same);
}

/// Adds the raised floating-point exceptions to the state. `a` and `b` are
/// free.
fn collect_exceptions(asm: &mut Assembler, a: Reg, b: Reg) {
    asm.mrs(a, System::Fpsr);
    asm.transfer(Transfer::Ldr, b, STATE, A32NativeState::FP_RAISED_OFFSET);
    asm.rrr(Shifted::Orr, b, b, a);
    asm.transfer(Transfer::Str, b, STATE, A32NativeState::FP_RAISED_OFFSET);
}

/// Emits the entry, exit and service code. All callee-saved registers of the
/// host are saved in the frame of the entry. The service code leaves the raised
/// exceptions in FPSR.
pub(super) fn compile_runtime() -> RuntimeCode {
    const FRAME: i32 = 160;
    let mut asm = Assembler::default();
    let restore_host = asm.new_label();
    // X19-X30, and D8-D15, which have copies of extension registers.
    let host_registers = (19..30)
        .step_by(2)
        .map(|register| (Pair::StpX, Pair::LdpX, register))
        .chain(
            (8..16)
                .step_by(2)
                .map(|register| (Pair::StpD, Pair::LdpD, register)),
        )
        .zip((0..FRAME).step_by(16));

    let enter = asm.position();
    let frame_down = add_immediate(FRAME as u32).expect("the frame size fits");
    asm.add_immediate_x(AddImmediate::Sub, SP, SP, frame_down);
    for ((store, _, register), offset) in host_registers.clone() {
        asm.pair(store, register, register + 1, SP, offset);
    }
    asm.mov_x(STATE, 0);
    asm.mov_x(T1, 1);
    asm.mrs(T0, System::Fpcr);
    asm.transfer(
        Transfer::Str,
        T0,
        STATE,
        A32NativeState::HOST_FP_CONTROL_OFFSET,
    );
    asm.msr(System::Fpsr, ZR);
    load_guest_status(&mut asm, T0, T2);
    load_guest_registers(&mut asm);
    asm.br(T1);

    let exit = asm.position();
    asm.transfer(Transfer::Str, T1, STATE, A32NativeState::EXIT_PC_OFFSET);
    asm.lsr_x(T1, T1, 32);
    asm.transfer(Transfer::Str, T1, STATE, A32NativeState::EXIT_IT_OFFSET);
    store_guest_registers(&mut asm);
    collect_exceptions(&mut asm, T0, T2);
    store_guest_status(&mut asm, T0, T2);
    asm.bind(restore_host);
    for ((_, load, register), offset) in host_registers {
        asm.pair(load, register, register + 1, SP, offset);
    }
    asm.add_immediate_x(AddImmediate::Add, SP, SP, frame_down);
    asm.ret();

    let service = asm.position();
    let service_label = asm.new_label();
    asm.bind(service_label);
    store_guest_registers(&mut asm);
    store_guest_status(&mut asm, 0, 1);
    // X25 is a scratch register of single instructions, so it is free here
    // and survives the call.
    asm.mov_x(T3, 30);
    asm.mov_x(0, STATE);
    asm.mov(1, T2);
    asm.mov_x(2, T1);
    asm.transfer(Transfer::LdrX, T0, STATE, A32NativeState::SERVICE_OFFSET);
    asm.blr(T0);
    asm.cbz(0, restore_host);
    asm.mov(T2, 0);
    let returns = asm.new_label();
    asm.add_immediate(AddImmediate::Sub, 0, 0, A32_SERVICE_JUMP);
    asm.cbnz(0, returns);
    asm.transfer(Transfer::LdrX, T3, STATE, A32NativeState::JUMP_CODE_OFFSET);
    asm.bind(returns);
    load_guest_status(&mut asm, 0, 1);
    load_guest_registers(&mut asm);
    asm.br(T3);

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
