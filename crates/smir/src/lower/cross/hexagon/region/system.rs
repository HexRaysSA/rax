//! Instructions of an operating system with all of their effects in registers:
//! transfers of guest and supervisor registers, the controls of interrupts,
//! the locks of the hardware, searches of the translation buffer, traps, and
//! returns from handlers.
//!
//! The frame has a copy of the registers that a region uses. The owner takes
//! over the changed ones behind each run, or when it needs them. A packet
//! exits in front of itself if it has any other effect: if it enables an
//! interrupt that is due, changes the address space or the vector context, or
//! releases a lock that another thread wants.
use super::emit::{Flow, Packet};
use super::values::{Id, Recorder, Step, Value};
use super::*;
use crate::abi::hexagon::frame::{SYSTEM_IN, SYSTEM_OUT};
use OpWidth::{W32, W64};
use decode::{
    DecodedInsn, GuestTransfer, InterruptOperation, SupervisorOperation, SupervisorTransfer,
    SystemOperation, TlbCommand, TlbOperation,
};
use rax_model_hexagon::hardware::{Hardware, MAX_THREADS};
use rax_model_hexagon::hvm::trap_operands;

/// What stands behind the system instructions of a program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum System {
    /// The host, which gets every trap.
    #[default]
    Host,
    /// The virtual machine that `trap1` calls.
    Virtual,
    /// One of the hardware threads of a processor with a Monitor.
    Monitor { thread: u8, threads: u8 },
}

/// Numbers of supervisor registers.
const STID: usize = 2;
const ELR: usize = 3;
const BADVA0: usize = 4;
const SSR: usize = 6;
const CCR: usize = 7;
const BADVA: usize = 9;
const IMASK: usize = 10;
const EVB: usize = 16;
const SYSCFG: usize = 18;
const IPENDAD: usize = 20;
const VID: usize = 21;
const VID1: usize = 22;
const SCHEDCFG: usize = 25;
const PCYCLE: usize = 30;
const TIMER: usize = 56;
const IPEND: usize = 101;
const IAD: usize = 102;
/// The registers above read as zero. Their cells hold what belongs to all
/// threads: IMASK and the priority of each one, the locks whose release needs
/// the owner of the frame, the lines with a successor in the interrupt
/// controller of the board, and the lines that left IAD since the last run.
const MASKS: usize = 106;
const PRIORITIES: usize = MASKS + MAX_THREADS;
const SHARED_LOCKS: usize = PRIORITIES + MAX_THREADS;
const SUCCESSORS: usize = SHARED_LOCKS + 1;
const ANSWERED: usize = SUCCESSORS + 1;
const _: () = assert!(ANSWERED < SUPERVISOR_CELLS);

const CAUSE: u32 = 0xff;
const UM: u32 = 1 << 16;
const EX: u32 = 1 << 17;
const SS: u32 = 1 << 30;
/// Fields of SSR that select the address space, the vector context and what
/// UPCYCLE shows: ASID, CE, XA and XE.
const CONTEXT: u32 = 0x7f << 8 | 1 << 23 | 0b1_0111 << 27;
/// CCR.GTE and CCR.GRE, with which a guest mode handles `trap0` and gets some
/// services from `trap1`.
const GTE: u32 = 1 << 25;
const GRE: u32 = 1 << 27;
/// SYSCFG.GIE
const GIE: u32 = 1 << 4;
const TLB_LOCK: u32 = 1 << 11;
const K0_LOCK: u32 = 1 << 12;
const PRIORITY: u32 = 0xff << 16;

/// Set of supervisor registers and of the cells above them.
const fn set(registers: &[usize]) -> u128 {
    let mut set = 0;
    let mut index = 0;
    while index < registers.len() {
        set |= 1 << registers[index];
        index += 1;
    }
    set
}

/// Registers on which interrupts, clocks and devices depend. The owner of the
/// frame takes them over behind every run.
pub(super) const EVENTS: u128 = set(&[
    STID, SSR, IMASK, SYSCFG, VID, VID1, SCHEDCFG, IPEND, IAD, ANSWERED,
]) | ((1 << (2 * MAX_THREADS)) - 1) << MASKS;
/// The S registers that a transfer can write have these numbers.
pub(super) const FILE: u128 = (1 << MASKS) - 1;
/// Registers that a device can change behind a run.
pub(super) const VOLATILE: u128 = set(&[VID, VID1, IPEND, SUCCESSORS, ANSWERED]);
/// What decides whether a program is a Monitor.
pub(super) const STATUS: u128 = 1 << SSR;

/// Register that only a privileged program can access, or what native code
/// has to know of the system besides them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemRegister {
    Guest(u8),
    /// The interrupt enable of a virtual processor.
    Enable,
    /// One in the user mode of a virtual processor.
    User,
    /// Address of the event vectors of a virtual processor. It is odd if
    /// there are none.
    Vectors,
    /// Number of a virtual processor.
    Processor,
    Supervisor(u8),
    /// IMASK and the priority in STID of another hardware thread.
    Mask(u8),
    Priority(u8),
    /// The lock bits of SYSCFG that are more than a bit for this thread.
    SharedLocks,
    /// Lines that raise another request as soon as they leave IAD.
    Successors,
    /// Lines that left IAD since the last run.
    Answered,
}

impl SystemRegister {
    pub(super) fn cell(self) -> usize {
        match self {
            Self::Guest(index) => GUEST + usize::from(index),
            Self::Enable => ENABLE,
            Self::User => USER,
            Self::Vectors => HANDLERS,
            Self::Processor => PROCESSOR,
            Self::Supervisor(index) => SUPERVISOR + usize::from(index),
            Self::Mask(thread) => SUPERVISOR + MASKS + usize::from(thread),
            Self::Priority(thread) => SUPERVISOR + PRIORITIES + usize::from(thread),
            Self::SharedLocks => SUPERVISOR + SHARED_LOCKS,
            Self::Successors => SUPERVISOR + SUCCESSORS,
            Self::Answered => SUPERVISOR + ANSWERED,
        }
    }

    /// The register with this number in `Registers::guest`.
    pub(super) fn guest(number: usize) -> Self {
        match GUEST + number {
            ENABLE => Self::Enable,
            USER => Self::User,
            HANDLERS => Self::Vectors,
            PROCESSOR => Self::Processor,
            _ => Self::Guest(number as u8),
        }
    }

    /// The register with this number in `Registers::supervisor`.
    pub(super) fn supervisor(number: usize) -> Self {
        match number {
            MASKS..PRIORITIES => Self::Mask((number - MASKS) as u8),
            PRIORITIES..SHARED_LOCKS => Self::Priority((number - PRIORITIES) as u8),
            SHARED_LOCKS => Self::SharedLocks,
            SUCCESSORS => Self::Successors,
            ANSWERED => Self::Answered,
            _ => Self::Supervisor(number as u8),
        }
    }
}

/// What a virtual processor has besides its event registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualState {
    /// It takes interrupts.
    pub enable: bool,
    pub user: bool,
    /// Address of the event vectors, a multiple of four.
    pub vectors: Option<u32>,
    pub processor: u32,
}

/// Copies of whole groups of registers. A system call moves all of them
/// between two frames.
impl RegionFrame {
    pub fn guest_registers(&self) -> [u32; EVENT_REGISTERS] {
        std::array::from_fn(|index| self.cell(GUEST + index) as u32)
    }

    pub fn set_guest_registers(&mut self, values: &[u32; EVENT_REGISTERS]) {
        for (cell, value) in self.cells_mut()[GUEST..].iter_mut().zip(values) {
            *cell = u64::from(*value);
        }
    }

    pub fn set_virtual_state(&mut self, state: VirtualState) {
        // No multiple of four has the lowest bit.
        const NO_VECTORS: u32 = 1;
        let cells = self.cells_mut();
        cells[ENABLE] = state.enable.into();
        cells[USER] = state.user.into();
        cells[HANDLERS] = state.vectors.unwrap_or(NO_VECTORS).into();
        cells[PROCESSOR] = state.processor.into();
    }

    /// Whether a virtual processor takes interrupts, and whether it is in its
    /// user mode.
    pub fn virtual_modes(&self) -> [bool; 2] {
        [ENABLE, USER].map(|cell| self.cell(cell) != 0)
    }

    /// Copy the selected S registers, which are among
    /// `Registers::SUPERVISOR`, from the banks of 32 registers of a Monitor.
    pub fn load_supervisor(&mut self, banks: &[[u32; 32]; 4], selected: u128) {
        let values = banks.as_flattened();
        for index in frame::bits(selected) {
            self.cells_mut()[SUPERVISOR + index] = values[index].into();
        }
    }

    /// Those of the selected S registers that differ from the banks.
    pub fn changed_supervisor(&self, banks: &[[u32; 32]; 4], selected: u128) -> u128 {
        let values = banks.as_flattened();
        frame::bits(selected)
            .filter(|&index| self.cell(SUPERVISOR + index) as u32 != values[index])
            .fold(0, |set, index| set | 1 << index)
    }

    /// Numbers and values of the selected S registers.
    pub fn supervisor_registers(&self, selected: u128) -> impl Iterator<Item = (u8, u32)> {
        frame::bits(selected).map(|index| (index as u8, self.cell(SUPERVISOR + index) as u32))
    }
}

fn register(index: usize) -> usize {
    SUPERVISOR + index
}

/// Results of an instruction, as (cell, value).
pub(super) type Results = Vec<(usize, Id)>;

impl Recorder {
    fn home(&mut self, cell: usize) -> Id {
        self.value(Value::Home(cell))
    }

    fn and(&mut self, a: Id, mask: u32) -> Id {
        let mask = self.constant(mask.into());
        self.value(Value::Binary(And, W32, a, mask))
    }

    fn or(&mut self, a: Id, b: Id) -> Id {
        self.value(Value::Binary(Or, W32, a, b))
    }

    /// `a & !b`
    fn without(&mut self, a: Id, b: Id) -> Id {
        let ones = self.constant(0xffff_ffff);
        let rest = self.value(Value::Binary(Xor, W32, b, ones));
        self.value(Value::Binary(And, W32, a, rest))
    }

    fn shifted(&mut self, a: Id, count: u32) -> Id {
        let count = self.constant(count.into());
        self.value(Value::Binary(Shl, W32, a, count))
    }

    fn bit(&mut self, a: Id, mask: u32) -> Id {
        self.field(a, mask.trailing_zeros(), 1, false)
    }

    fn guard(&mut self, exit: Id) {
        if self.as_constant(exit) != Some(0) {
            self.step(Step::Guard(exit), 0);
        }
    }

    /// Leave the packet to the vCPU if this cell is not zero.
    fn deny(&mut self, cell: usize) {
        let denied = self.home(cell);
        self.guard(denied);
    }

    /// Value of an S register at packet entry.
    fn supervisor(&mut self, index: usize) -> Id {
        match index {
            BADVA => {
                // SSR.BVS selects one of the two addresses.
                let status = self.home(register(SSR));
                let second = self.field(status, 22, 1, false);
                let [a, b] = [0, 1].map(|half| self.home(register(BADVA0 + half)));
                self.value(Value::Select(second, b, a))
            }
            IPENDAD => {
                let pending = self.home(register(IPEND));
                let pending = self.field(pending, 0, 16, false);
                let disabled = self.home(register(IAD));
                let disabled = self.shifted(disabled, 16);
                self.or(disabled, pending)
            }
            PCYCLE..=31 => {
                let cycles = self.counter(Counter::PCycle);
                self.field(cycles, 32 * (index - PCYCLE) as u32, 32, false)
            }
            TIMER..=57 => {
                // C31:30 has the same timer, but can be hidden.
                let mask = self.home(TIMER_MASK);
                let zero = self.constant(0);
                let hidden = self.value(Value::Compare(Condition::Eq, W64, mask, zero));
                self.guard(hidden);
                let time = self.counter(Counter::Timer);
                self.field(time, 32 * (index - TIMER) as u32, 32, false)
            }
            MASKS.. => self.constant(0),
            _ => self.home(register(index)),
        }
    }

    /// Leave the packet to the vCPU if an interrupt is due behind it. No
    /// interrupt is due in front of it. The vCPU also gets the packet if
    /// SCHEDCFG steers the interrupt to another thread.
    fn guard_interrupts(&mut self, results: &Results) {
        let mut value = |index: usize| {
            let cell = register(index);
            let new = results.iter().find(|&&(to, _)| to == cell);
            new.map_or_else(|| self.home(cell), |&(_, id)| id)
        };
        let [pending, disabled, masked, status, config] =
            [IPEND, IAD, IMASK, SSR, SYSCFG].map(&mut value);
        let blocked = self.or(disabled, masked);
        let lines = self.without(pending, blocked);
        // SSR.IE is the bit above SSR.EX.
        let ex = self.constant(EX.into());
        let open = self.value(Value::Binary(Xor, W32, status, ex));
        let one = self.constant(1);
        let above = self.value(Value::Binary(Shr, W32, open, one));
        let open = self.value(Value::Binary(And, W32, open, above));
        let open = self.bit(open, EX);
        let enabled = self.bit(config, GIE);
        let open = self.value(Value::Binary(And, W32, open, enabled));
        let zero = self.constant(0);
        let all = self.value(Value::Binary(Sub, W32, zero, open));
        let due = self.value(Value::Binary(And, W32, lines, all));
        self.guard(due);
    }

    /// Leave the packet to the vCPU if this value of SSR ends the Monitor
    /// mode or selects another context.
    fn guard_status(&mut self, new: Id) {
        let old = self.home(register(SSR));
        let changed = self.value(Value::Binary(Xor, W32, old, new));
        let context = self.and(changed, CONTEXT);
        // SSR.UM is the bit below SSR.EX.
        let ex = self.constant(EX.into());
        let handler = self.value(Value::Binary(Xor, W32, new, ex));
        let one = self.constant(1);
        let above = self.value(Value::Binary(Shr, W32, handler, one));
        let leaves = self.value(Value::Binary(And, W32, handler, above));
        let leaves = self.and(leaves, UM);
        let exit = self.or(context, leaves);
        self.guard(exit);
    }

    pub(super) fn into_packet(self, registers: Results, flow: Flow) -> Packet {
        let is_old = |&(cell, id): &(usize, Id)| self.as_value(id) != Some(Value::Home(cell));
        Packet {
            registers: registers.into_iter().filter(is_old).collect(),
            steps: self.steps,
            stores: Vec::new(),
            kernels: Vec::new(),
            lines: Vec::new(),
            placed: Vec::new(),
            amounts: Vec::new(),
            flow,
            lock: None,
            single: false,
        }
    }
}

/// The system instruction that other instructions can accompany.
pub(super) enum Transfer {
    Guest(GuestTransfer),
    Supervisor(SupervisorTransfer),
    /// Of the IMASK or the priorities of all threads.
    Threads {
        access: SupervisorTransfer,
        thread: u8,
        threads: u8,
    },
}

impl Transfer {
    /// None if the vCPU has to do it.
    pub(super) fn new(
        guest: Option<GuestTransfer>,
        supervisor: Option<SupervisorTransfer>,
        system: System,
    ) -> Option<Self> {
        if let Some(access) = guest {
            let last = access.guest + u8::from(access.pair);
            let known = supervisor.is_none() && usize::from(last) < EVENT_REGISTERS;
            return known.then_some(Self::Guest(access));
        }
        let access = supervisor?;
        if access.addresses_threads() {
            let System::Monitor { thread, threads } = system else {
                return None;
            };
            return Some(Self::Threads {
                access,
                thread,
                threads,
            });
        }
        // SYSCFG belongs to the translation, the caches and the clocks. PCYCLE
        // is another name of UPCYCLE.
        let writes = access.writes_system();
        let last = access.system + u8::from(access.pair);
        let refused = |index| writes && matches!(usize::from(index), SYSCFG | PCYCLE | 31);
        let known = last < 128 && !(access.system..=last).any(refused);
        known.then_some(Self::Supervisor(access))
    }

    /// Cell for the IMASK or the priority of another thread.
    fn bank(access: SupervisorTransfer, thread: u8) -> usize {
        let base = if usize::from(access.system) == IMASK {
            MASKS
        } else {
            PRIORITIES
        };
        register(base + usize::from(thread))
    }

    /// Leave the packet to the vCPU without the privilege, and supply the old
    /// values.
    pub(super) fn begin(&self, recorder: &mut Recorder) {
        match *self {
            Self::Guest(access) => {
                recorder.deny(GUEST_DENIED);
                for index in access.guest..=access.guest + u8::from(access.pair) {
                    let value = recorder.home(GUEST + usize::from(index));
                    recorder
                        .cells
                        .insert(SYSTEM_IN + usize::from(index & 1), value);
                }
            }
            Self::Supervisor(access) => {
                recorder.deny(SUPERVISOR_DENIED);
                if access.operation == SupervisorOperation::Write {
                    return;
                }
                for index in access.system..=access.system + u8::from(access.pair) {
                    let value = recorder.supervisor(index.into());
                    recorder
                        .cells
                        .insert(SYSTEM_IN + usize::from(index & 1), value);
                }
            }
            Self::Threads {
                access,
                thread: own,
                threads,
            } => {
                recorder.deny(SUPERVISOR_DENIED);
                for thread in 0..MAX_THREADS as u8 {
                    let value = if thread >= threads {
                        recorder.constant(0)
                    } else if thread != own {
                        recorder.home(Self::bank(access, thread))
                    } else {
                        let value = recorder.home(register(access.system.into()));
                        let mask = match usize::from(access.system) {
                            STID => PRIORITY,
                            _ => u32::MAX,
                        };
                        recorder.and(value, mask)
                    };
                    recorder
                        .cells
                        .insert(SYSTEM_IN + usize::from(thread), value);
                }
            }
        }
    }

    /// New values of the system registers.
    pub(super) fn results(&self, recorder: &mut Recorder) -> Results {
        let mut results = Vec::new();
        match *self {
            Self::Guest(access) => {
                for index in access.guest..=access.guest + u8::from(access.pair) {
                    if access.to_guest {
                        let value = recorder.cell(SYSTEM_OUT + usize::from(index & 1));
                        results.push((GUEST + usize::from(index), recorder.word(value)));
                    }
                }
            }
            Self::Supervisor(access) if access.writes_system() => {
                for index in access.system..=access.system + u8::from(access.pair) {
                    let value = recorder.cell(SYSTEM_OUT + usize::from(index & 1));
                    let value = recorder.word(value);
                    Self::write(recorder, access.operation, index, value, &mut results);
                }
                let enables = match access.operation {
                    SupervisorOperation::Interrupt(operation) => matches!(
                        operation,
                        InterruptOperation::Raise | InterruptOperation::Enable
                    ),
                    _ => results.iter().any(|&(cell, _)| {
                        matches!(cell - SUPERVISOR, STID | SSR | IMASK | SCHEDCFG)
                    }),
                };
                if enables {
                    recorder.guard_interrupts(&results);
                }
            }
            Self::Supervisor(_) => {}
            Self::Threads {
                access,
                thread: own,
                threads,
            } if access.writes_system() => {
                for thread in 0..threads {
                    let value = recorder.cell(SYSTEM_OUT + usize::from(thread));
                    let mut value = recorder.word(value);
                    let is_priority = usize::from(access.system) == STID;
                    if is_priority {
                        value = recorder.and(value, PRIORITY);
                    }
                    if thread != own {
                        results.push((Self::bank(access, thread), value));
                        continue;
                    }
                    let cell = register(access.system.into());
                    if is_priority {
                        let old = recorder.home(cell);
                        let number = recorder.and(old, 0xff);
                        value = recorder.or(value, number);
                    }
                    results.push((cell, value));
                }
                recorder.guard_interrupts(&results);
            }
            Self::Threads { .. } => {}
        }
        results
    }

    fn write(
        recorder: &mut Recorder,
        operation: SupervisorOperation,
        index: u8,
        value: Id,
        results: &mut Results,
    ) {
        let cell = register(index.into());
        if let SupervisorOperation::Interrupt(operation) = operation {
            if operation == InterruptOperation::Enable {
                let old = recorder.home(cell);
                let cleared = recorder.without(old, value);
                let successors = recorder.home(register(SUCCESSORS));
                let signals = recorder.value(Value::Binary(And, W32, cleared, successors));
                recorder.guard(signals);
                let answered = recorder.home(register(ANSWERED));
                let answered = recorder.or(answered, cleared);
                results.push((register(ANSWERED), answered));
            }
            results.push((cell, value));
            return;
        }
        let mask = Hardware::writable(index);
        if mask == 0 {
            return;
        }
        let mut value = recorder.and(value, mask);
        if mask != u32::MAX && usize::from(index) != ELR {
            let old = recorder.home(cell);
            let kept = recorder.and(old, !mask);
            value = recorder.or(kept, value);
        }
        if usize::from(index) == SSR {
            recorder.guard_status(value);
        }
        results.push((cell, value));
    }
}

/// Number of a request that `request` answers.
const REQUESTS: [TlbCommand; 3] = [TlbCommand::Probe, TlbCommand::Read, TlbCommand::Overlap];

/// Answer a request to the translation buffer that changes nothing. The
/// arguments are the address of the hardware and the operands.
///
/// # Safety
/// `arguments` are the cells from `REQUEST` of a frame. The owner of the frame
/// has given it a hardware that exists and does not change while the region
/// runs (`RegionFrame::set_hardware`).
pub(super) unsafe extern "C" fn request(arguments: *const u64, number: u32) -> u64 {
    // SAFETY: See above. The frame has three cells for the arguments.
    let ([hardware, operand, entry], command) = unsafe {
        let arguments = &*arguments.cast::<[u64; 3]>();
        (*arguments, REQUESTS[number as usize])
    };
    // SAFETY: See above.
    let hardware = unsafe { &*(hardware as usize as *const Hardware) };
    hardware.request_tlb(command, operand as u32, entry).value
}

/// Record an instruction that is alone in its packet. None if the vCPU has to
/// execute it.
pub(super) fn solo(isa: HexagonIsa, pc: u32, word: u32, system: System) -> Option<Packet> {
    const LAST_WORD: u32 = 0b11 << 14;
    if word & LAST_WORD != LAST_WORD {
        return None;
    }
    let mut recorder = Recorder::new(cfg!(target_arch = "aarch64"), false, None);
    let next = pc.wrapping_add(4);
    if let Some((register, number)) = trap_operands(word)
        && !matches!(system, System::Monitor { .. })
    {
        let (registers, flow) = match (register, number, system) {
            (1.., _, _) => return None,
            (0, 1, System::Virtual) => recorder.virtual_return(),
            _ => (recorder.service(number)?, Flow::Constant(next)),
        };
        return Some(recorder.into_packet(registers, flow));
    }
    let (decoded, _) = decode::packet_word(word, None, isa).ok()?;
    let (registers, flow) = match (decoded.insn, system) {
        (DecodedInsn::Trap0 { imm }, System::Virtual) => recorder.virtual_trap(next, imm),
        (DecodedInsn::Trap0 { imm }, System::Monitor { .. }) => {
            recorder.monitor_trap(next, imm, false)
        }
        (DecodedInsn::Trap1 { imm, .. }, System::Monitor { .. }) => {
            recorder.monitor_trap(next, imm, true)
        }
        (DecodedInsn::Rte, System::Monitor { .. }) => recorder.monitor_return(),
        (DecodedInsn::System(SystemOperation::Tlb(operation)), System::Monitor { .. }) => {
            (recorder.command(operation)?, Flow::Constant(next))
        }
        _ => return None,
    };
    Some(recorder.into_packet(registers, flow))
}

impl Recorder {
    /// Services of the virtual machine that only move registers or read the
    /// time. The others change the memory map, the controller or the clocks,
    /// or leave the instruction stream.
    fn service(&mut self, number: u8) -> Option<Results> {
        self.deny(SERVICES_DENIED);
        let mut registers = Vec::new();
        match number {
            // vmversion
            0 => registers.push((0, self.constant(0x700))),
            // vmsetie, which returns the old enable.
            3 => {
                let argument = self.home(0);
                let enable = self.field(argument, 0, 1, false);
                self.guard_enable(enable);
                let old = self.home(ENABLE);
                registers.push((0, old));
                registers.push((ENABLE, enable));
            }
            // vmgetie
            4 => registers.push((0, self.home(ENABLE))),
            // vmgettime
            14 => {
                let time = self.counter(Counter::Time);
                registers.push((0, self.field(time, 0, 32, false)));
                registers.push((1, self.field(time, 32, 32, false)));
            }
            // vmvpid
            20 => registers.push((0, self.home(PROCESSOR))),
            // vmsetregs
            21 => {
                for index in 0..EVENT_REGISTERS {
                    let value = self.home(index);
                    registers.push((GUEST + index, self.word(value)));
                }
            }
            // vmgetregs
            22 => {
                for index in 0..EVENT_REGISTERS {
                    registers.push((index, self.home(GUEST + index)));
                }
            }
            _ => return None,
        }
        Some(registers)
    }

    /// Leave the packet to the vCPU if a virtual processor takes an interrupt
    /// with this enable.
    fn guard_enable(&mut self, enable: Id) {
        let ready = self.home(READY);
        let interrupt = self.value(Value::Binary(And, W64, enable, ready));
        self.guard(interrupt);
    }

    /// Exchange R29 with G2 on the way into or out of the user mode.
    fn exchange_stacks(&mut self, user: Id) -> Results {
        const SP: usize = 29;
        let [stack, other] = [SP, GUEST + 2].map(|cell| self.home(cell));
        let stacks = [(SP, other, stack), (GUEST + 2, stack, other)];
        stacks
            .map(|(cell, a, b)| (cell, self.value(Value::Select(user, a, b))))
            .into()
    }

    /// 80-NB419-3 §5: The event registers get the state in front of a trap.
    fn virtual_trap(&mut self, next: u32, number: u8) -> (Results, Flow) {
        const VECTOR: u64 = 4 * 5;
        let vectors = self.home(HANDLERS);
        let missing = self.field(vectors, 0, 1, false);
        self.guard(missing);
        let user = self.home(USER);
        let enable = self.home(ENABLE);
        let mode = self.shifted(user, 31);
        let enable = self.shifted(enable, 30);
        let mode = self.or(mode, enable);
        let number = self.constant(number.into());
        let status = self.or(mode, number);
        let mut registers = self.exchange_stacks(user);
        let zero = self.constant(0);
        registers.extend([
            (GUEST, self.constant(next.into())),
            (GUEST + 1, status),
            (USER, zero),
            (ENABLE, zero),
        ]);
        let vector = self.constant(VECTOR);
        let target = self.value(Value::Binary(Add, W32, vectors, vector));
        (registers, Flow::Switch { target, trap: true })
    }

    /// vmrte
    fn virtual_return(&mut self) -> (Results, Flow) {
        self.deny(SERVICES_DENIED);
        let [target, status] = [0, 1].map(|index| self.home(GUEST + index));
        let user = self.field(status, 31, 1, false);
        let enable = self.field(status, 30, 1, false);
        self.guard_enable(enable);
        let mut registers = self.exchange_stacks(user);
        registers.extend([(USER, user), (ENABLE, enable)]);
        (registers, Self::resume(user, target))
    }

    /// Continue at `target`, in another mode if `leaves` is not zero.
    fn resume(leaves: Id, target: Id) -> Flow {
        let switch = Flow::Switch {
            target,
            trap: false,
        };
        let stay = Flow::Value {
            target,
            predicted: Vec::new(),
        };
        Flow::Select(leaves, Box::new(switch), Box::new(stay))
    }

    /// V69 PRM p.366. The vCPU handles a trap of a handler, which is another
    /// exception, and one that the guest mode gets. If `serves`, it is a
    /// `trap1`, which can be a service for that mode.
    fn monitor_trap(&mut self, next: u32, number: u8, serves: bool) -> (Results, Flow) {
        const VECTORS: [u64; 2] = [4 * 8, 4 * 9];
        let status = self.home(register(SSR));
        let nested = self.bit(status, EX);
        self.guard(nested);
        let virtualized = match (serves, number) {
            (false, _) => GTE,
            (true, 1 | 3 | 4 | 6) => GRE,
            (true, _) => 0,
        };
        if virtualized != 0 {
            let controls = self.home(register(CCR));
            let virtualized = self.bit(controls, virtualized);
            self.guard(virtualized);
        }
        let status = self.and(status, !CAUSE);
        let cause = self.constant(u64::from(EX) | u64::from(number));
        let registers = vec![
            (register(SSR), self.or(status, cause)),
            (register(ELR), self.constant(next.into())),
        ];
        let vectors = self.home(register(EVB));
        let vector = self.constant(VECTORS[usize::from(serves)]);
        let target = self.value(Value::Binary(Add, W32, vectors, vector));
        (registers, Flow::Switch { target, trap: true })
    }

    /// V69 PRM p.337. The return also releases the lock of the translation
    /// buffer, which a miss has taken. The vCPU executes it if the program
    /// steps, because the exception comes behind the next packet.
    fn monitor_return(&mut self) -> (Results, Flow) {
        self.deny(SUPERVISOR_DENIED);
        let old = self.home(register(SSR));
        let steps = self.bit(old, SS);
        self.guard(steps);
        let status = self.and(old, !EX);
        let mut registers = self.release(TLB_LOCK);
        registers.push((register(SSR), status));
        self.guard_interrupts(&registers);
        let leaves = self.bit(old, UM);
        let target = self.home(register(ELR));
        (registers, Self::resume(leaves, target))
    }

    fn acquire(&mut self, lock: u32) -> Results {
        let config = self.home(register(SYSCFG));
        let taken = self.bit(config, lock);
        self.guard(taken);
        let lock = self.constant(lock.into());
        vec![(register(SYSCFG), self.or(config, lock))]
    }

    fn release(&mut self, lock: u32) -> Results {
        let shared = self.home(register(SHARED_LOCKS));
        let shared = self.bit(shared, lock);
        self.guard(shared);
        let config = self.home(register(SYSCFG));
        vec![(register(SYSCFG), self.and(config, !lock))]
    }

    /// Commands for the translation buffer that do not change it.
    fn command(&mut self, operation: TlbOperation<u8>) -> Option<Results> {
        self.deny(SUPERVISOR_DENIED);
        match operation.command {
            TlbCommand::AcquireTlb => return Some(self.acquire(TLB_LOCK)),
            TlbCommand::ReleaseTlb => return Some(self.release(TLB_LOCK)),
            TlbCommand::AcquireK0 => return Some(self.acquire(K0_LOCK)),
            TlbCommand::ReleaseK0 => return Some(self.release(K0_LOCK)),
            _ => {}
        }
        let number = REQUESTS
            .iter()
            .position(|&known| known == operation.command)?;
        let zero = self.constant(0);
        let argument = match operation.argument {
            Some(source) => self.home(source.into()),
            None => zero,
        };
        let entry = match operation.entry {
            Some(pair) => {
                let [low, high] = pair.map(|source| self.home(source.into()));
                let distance = self.constant(32);
                let high = self.value(Value::Binary(Shl, W64, high, distance));
                self.value(Value::Binary(Or, W64, high, low))
            }
            None => zero,
        };
        let request = Step::Request {
            number: number as u32,
            operands: [argument, entry],
        };
        let answer = self.step(request, 64);
        let mut registers = Vec::new();
        for (dst, lsb) in [(operation.result, 0), (operation.upper, 32)] {
            if let Some(dst) = dst {
                registers.push((usize::from(dst), self.field(answer, lsb, 32, false)));
            }
        }
        Some(registers)
    }
}
