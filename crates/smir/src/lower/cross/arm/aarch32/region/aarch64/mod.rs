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
mod exceptions;
mod media;
mod memory;
mod multiply;
mod scalar;
mod simd;
mod sync;
mod system;
mod vector;
mod vfp11;

use super::copies::{Access, BlockCopies};
use super::emit::{FloatControl, HostEmitter, Label, Route, RuntimeUse};
use super::op::{CalloutFlow, Exclusive, Insn, Op};
use super::simd::SimdOp;
use super::windows::Window;
use super::{Class, RegionConfig, RuntimeCode};
use crate::abi::aarch32::region::{
    A32_FAR_JUMP_ENTRIES, A32_FAR_JUMP_FOLD, A32_JUMP_ENTRIES, A32_JUMP_FOLD, A32_JUMP_SHIFT,
    A32_SERVICE_JUMP, A32_SITE_FIND, A32_WINDOWS, A32JumpTable, A32NativeState,
};
use asm::{
    AddImmediate, Assembler, Pair, Reg, SP, Shift, Shifted, System, Transfer, ZR, add_immediate,
    logical_immediate,
};
use copies::Copies;
use rax_model_arm::decoder::Condition;

pub(super) use exceptions::take_exceptions;

/// Scratch registers, free between instructions.
const T0: Reg = 15;
/// The address of an access, or the PC when the region ends.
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

/// Code placed after the block that needs it.
enum Stub {
    /// Returns the charge and leaves with the block unexecuted.
    Budget {
        entry: Label,
        instructions: u32,
        address: u32,
    },
    /// Calls the runtime with the address in [`T1`].
    Service {
        entry: Label,
        site: u32,
        retry: Label,
        resume: Label,
        /// The code at the labels runs with the Advanced SIMD control bits.
        standard_fp: bool,
    },
    /// Extends the reach of a branch.
    Jump { entry: Label, target: Label },
}

/// Optional instructions of the host.
#[derive(Clone, Copy, Debug, Default)]
struct HostFeatures {
    flagm: bool,
    fp16: bool,
    fhm: bool,
    aes: bool,
    sha2: bool,
    rdm: bool,
    dotprod: bool,
    i8mm: bool,
    fcma: bool,
    bf16: bool,
    lse: bool,
}

impl HostFeatures {
    /// Those that code for `config` can use.
    fn of(config: &RegionConfig) -> Self {
        use std::arch::is_aarch64_feature_detected as detected;
        if config.baseline_host {
            return HostFeatures::default();
        }
        HostFeatures {
            flagm: detected!("flagm"),
            fp16: detected!("fp16"),
            fhm: detected!("fhm"),
            aes: detected!("aes") && detected!("pmull"),
            sha2: detected!("sha2"),
            rdm: detected!("rdm"),
            dotprod: detected!("dotprod"),
            i8mm: detected!("i8mm"),
            fcma: detected!("fcma"),
            bf16: detected!("bf16"),
            lse: detected!("lse"),
        }
    }
}

pub(super) struct Emitter {
    asm: Assembler,
    config: RegionConfig,
    stubs: Vec<Stub>,
    /// Position of the first instruction that refers to a pending stub.
    stubs_from: usize,
    exit: Label,
    /// Asks the runtime for the block at the address in [`T1`].
    miss: Label,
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
}

/// Every AArch64 host runs regions.
pub(super) fn supported() -> bool {
    true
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
            stubs: Vec::new(),
            stubs_from: 0,
            exit,
            miss,
            features: HostFeatures::of(config),
            standard_fp: false,
            label_controls: Vec::new(),
            falls_through: false,
            copies: Copies::new(),
            route: Route::default(),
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

    fn enter_block(&mut self, instructions: u32, reserve: u32, address: u32) {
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
        self.push_stub(Stub::Budget {
            entry,
            instructions,
            address,
        });
    }

    fn charge(&mut self, instructions: u32) {
        self.asm
            .add_immediate(AddImmediate::Sub, BUDGET, BUDGET, instructions);
    }

    fn jump(&mut self, label: Label) {
        self.prepare_jump(label);
        self.asm.b(label);
        self.falls_through = false;
    }

    fn jump_if(&mut self, condition: Condition, label: Label) {
        self.prepare_jump(label);
        self.asm.b_cond(condition, label);
    }

    fn needs_entry(&self, label: Label) -> bool {
        self.label_controls[label.0] == Some(true) || self.copies.relies_on_copies(label)
    }

    fn enter_from_outside(&mut self, label: Label) {
        self.standard_fp = false;
        self.lose_copies();
        self.jump(label);
    }

    fn register_accesses(&mut self) -> Vec<Access> {
        self.take_accesses()
    }

    fn jump_if_register(&mut self, rn: u8, nonzero: bool, label: Label) {
        self.prepare_jump(label);
        if nonzero {
            self.asm.cbnz(rn, label);
        } else {
            self.asm.cbz(rn, label);
        }
    }

    fn leave(&mut self, address: u32) {
        self.use_guest_fp();
        let slot = A32JumpTable::index(address) as u32 * 16;
        self.asm.constant(T1, address);
        self.asm.transfer(Transfer::LdrX, T0, JUMP_TABLE, slot);
        self.asm.transfer(Transfer::LdrX, T2, JUMP_TABLE, slot + 8);
        self.jump_to_match(self.miss);
    }

    fn set_route(&mut self, route: Route) {
        self.route = route;
    }

    fn open_window(&mut self, window: &Window, miss: Label) {
        self.translate_window(window, miss);
    }

    fn set_register(&mut self, rd: u8, value: u32) {
        self.asm.constant(rd, value);
    }

    fn instruction(&mut self, insn: &Insn, site: u32, live: u8) -> Class {
        if insn.op.is_control() {
            self.use_guest_fp();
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
        !self.stubs.is_empty() && self.asm.position() - self.stubs_from > STUB_DISTANCE
    }

    fn flush_stubs(&mut self) {
        // TBZ and TBNZ lead to the short stubs, which so come first.
        let (services, near): (Vec<_>, Vec<_>) = std::mem::take(&mut self.stubs)
            .into_iter()
            .partition(|stub| matches!(stub, Stub::Service { .. }));
        for stub in near.into_iter().chain(services) {
            self.stub(stub);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.flush_stubs();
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
            Op::System(_) => {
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
                address,
            } => {
                self.asm.bind(entry);
                self.asm
                    .add_immediate(AddImmediate::Add, BUDGET, BUDGET, instructions);
                self.asm.constant(T1, address);
                self.asm.b(self.exit);
            }
            Stub::Service {
                entry,
                site,
                retry,
                resume,
                standard_fp,
            } => {
                self.asm.bind(entry);
                self.call_service(site);
                if standard_fp {
                    self.set_fp_control(self.standard_control());
                }
                self.reload_after_service(T2, retry, resume);
            }
            Stub::Jump { entry, target } => {
                self.asm.bind(entry);
                self.asm.b(target);
            }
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

    /// Emits what the code at `label` relies on, before a jump to it.
    fn prepare_jump(&mut self, label: Label) {
        self.switch_control_for(label);
        self.provide_copies(label);
    }

    /// Decides that the code at `label`, which nothing else has jumped to
    /// under other control bits, runs with FPCR as it is here. It has no
    /// copies of extension registers.
    fn expect_control(&mut self, label: Label) {
        let current = self.standard_fp;
        let control = *self.label_control(label).get_or_insert(current);
        debug_assert_eq!(control, current);
        self.copies.provide_nothing(label);
    }

    /// Places a label of a [`memory::Service`].
    fn bind_service(&mut self, label: Label) {
        self.copies.rely(label);
        self.asm.bind(label);
    }

    /// Has the runtime run the instruction, which goes on afterwards.
    fn serve(&mut self, site: u32) {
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

    /// Jumps to the code in [`T2`] if the jump cache entry in [`T0`] is for
    /// the address in [`T1`], and to `miss` otherwise.
    fn jump_to_match(&mut self, miss: Label) {
        self.asm.shifted_x(Shifted::Sub, T0, T0, T1, Shift::Lsl, 0);
        self.asm.cbnz_x(T0, miss);
        self.asm.br(T2);
        self.falls_through = false;
    }

    /// Goes on at the guest address in [`T1`], with the T bit in bit 0.
    fn leave_to_register(&mut self) {
        self.load_jump_entry(A32_JUMP_FOLD, A32_JUMP_ENTRIES, 0);
        self.jump_to_match(self.miss);
    }

    /// Loads the entry for the guest address in [`T1`] from the part of the
    /// jump cache that starts at the entry `first`. The address goes to
    /// [`T0`] and the code to [`T2`].
    fn load_jump_entry(&mut self, fold: u32, entries: usize, first: usize) {
        self.asm
            .shifted(Shifted::Eor, T2, T1, T1, Shift::Lsr, fold as u8);
        self.asm.ubfx(T2, T2, A32_JUMP_SHIFT, entries.ilog2());
        if first != 0 {
            self.asm
                .add_immediate(AddImmediate::Add, T2, T2, first as u32);
        }
        self.asm
            .shifted_x(Shifted::Add, T2, JUMP_TABLE, T2, Shift::Lsl, 4);
        self.asm.pair(Pair::LdpX, T0, T2, T2, 0);
    }

    /// The code at [`Self::miss`], for a target that another one has replaced
    /// in the first part of the jump cache.
    fn find_target(&mut self) {
        let unknown = self.asm.new_label();
        self.asm.bind(self.miss);
        self.load_jump_entry(A32_FAR_JUMP_FOLD, A32_FAR_JUMP_ENTRIES, A32_JUMP_ENTRIES);
        self.jump_to_match(unknown);
        self.asm.bind(unknown);
        self.call_service(A32_SITE_FIND);
    }

    /// Goes on at the value in [`T1`], which `write` turns into an address.
    fn leave_to_value(&mut self, write: super::op::PcWrite) {
        use super::op::PcWrite;
        match write {
            PcWrite::Interwork => {}
            PcWrite::Arm => self.logical_constant(asm::LogicalImmediate::And, T1, T1, !3),
            PcWrite::Thumb => self.logical_constant(asm::LogicalImmediate::Orr, T1, T1, 1),
        }
        self.leave_to_register();
    }

    /// A logical operation with a constant that has an immediate form.
    fn logical_constant(&mut self, op: asm::LogicalImmediate, rd: Reg, rn: Reg, value: u32) {
        let field = logical_immediate(value).expect("the constant is a rotated run of ones");
        self.asm.logical_immediate(op, rd, rn, field);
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

    /// Multiplies the low bit of each byte of `bits` by 0xff.
    fn expand_byte_mask(&mut self, bits: Reg, scratch: Reg) {
        self.asm
            .shifted(Shifted::Sub, scratch, ZR, bits, Shift::Lsl, 0);
        self.asm
            .shifted(Shifted::Add, bits, scratch, bits, Shift::Lsl, 8);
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

/// Emits the entry, exit and service code. Host X19-X30 are saved in the
/// frame of the entry; region code uses no other callee-saved register. The
/// service code leaves the raised exceptions in FPSR.
pub(super) fn compile_runtime() -> RuntimeCode {
    const FRAME: i32 = 96;
    let mut asm = Assembler::default();
    let restore_host = asm.new_label();

    let enter = asm.position();
    let frame_down = add_immediate(FRAME as u32).expect("the frame size fits");
    asm.add_immediate_x(AddImmediate::Sub, SP, SP, frame_down);
    for (index, register) in (19..30).step_by(2).enumerate() {
        asm.pair(Pair::StpX, register, register + 1, SP, index as i32 * 16);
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
    store_guest_registers(&mut asm);
    collect_exceptions(&mut asm, T0, T2);
    store_guest_status(&mut asm, T0, T2);
    asm.bind(restore_host);
    for (index, register) in (19..30).step_by(2).enumerate() {
        asm.pair(Pair::LdpX, register, register + 1, SP, index as i32 * 16);
    }
    asm.add_immediate_x(AddImmediate::Add, SP, SP, frame_down);
    asm.ret();

    let service = asm.position();
    store_guest_registers(&mut asm);
    store_guest_status(&mut asm, 0, 1);
    // X25 is a scratch register of single instructions, so it is free here
    // and survives the call.
    asm.mov_x(T3, 30);
    asm.mov_x(0, STATE);
    asm.mov(1, T2);
    asm.mov(2, T1);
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

    RuntimeCode {
        code: asm.finish(),
        enter,
        exit,
        service,
    }
}
