//! Native code for several packets with their branches and hardware loops.
//!
//! A region keeps the registers in the same frame as a single packet. The
//! most used cells stay in host registers from entry to exit. A packet
//! commits only after its last check, so the region can leave in front of
//! any packet with the exact architectural state. Plain RAM is accessed
//! through a table of host pages that the vCPU fills. Every other access,
//! and every packet that needs the vCPU, leaves the region in front of its
//! packet. The vCPU then executes that packet and enters the region again.
//! A region that ends at a packet of another region continues there without
//! the vCPU if the frame has a link to that packet.
use super::memory::Boundary;
use super::*;
use crate::abi::hexagon::frame::CONTROL;
use crate::abi::hexagon::vectors::VECTOR_CELLS;
use crate::lower::positions::{self, Position};
use rax_model_hexagon::decode::{self, PacketRules};
use std::collections::HashMap;
use std::ops::{Range, RangeInclusive};

#[cfg(any(test, target_arch = "aarch64"))]
mod aarch64;
mod amounts;
mod counters;
mod emit;
mod float;
mod form;
mod frame;
mod loops;
mod machine;
mod overlaps;
mod place;
mod service;
mod simplify;
mod streams;
mod system;
#[cfg(test)]
mod tests;
mod timer;
mod values;
#[cfg(any(test, target_arch = "x86_64"))]
mod x86_64;

use emit::carry::{CellCopy, Wanted};
use emit::{Cold, Emission, Flow, Links, Packet, Rescue};
use form::Node;
pub use frame::{PAGE, PageSet, RegionFrame, Reservation};
use loops::Copied;
use machine::{Label, Machine, Phys};
pub use service::{ElementAccess, ElementRequest};
pub use system::{System, SystemRegister, VirtualState};
pub use timer::{MAX_RUN, Timer};
use values::{Elements, Recorder, Step, Value};

// Cells of a region frame. The DECbin rows keep their packet position.
const BUDGET: usize = FIRST_TEMP + CABAC_ROWS;
const MISS: usize = BUDGET + 1;
/// Vector lines that the entered regions can change. Bits 0 to 31 stand for
/// V0..V31 and bits 32 to 35 for Q0..Q3.
const LINES: usize = MISS + 1;
/// Reservation of a load-locked instruction that ran in native code: the
/// host and guest addresses of its bytes and their number. The host address
/// and the number are zero without a reservation.
const RESERVED_HOST: usize = LINES + 1;
const RESERVED_ADDRESS: usize = RESERVED_HOST + 1;
const RESERVED_BYTES: usize = RESERVED_ADDRESS + 1;
/// Not zero if the vCPU has to execute load-locked instructions.
const LOCKED: usize = RESERVED_BYTES + 1;
/// First and last address that gathers and then that scatters may use. The
/// last one is zero if nothing is known, and no request ends there.
const RANGES: usize = LOCKED + 1;
const RANGE_CELLS: usize = 4;
/// Guest registers G0..G3, the interrupt enable, the mode, the event vectors and
/// the number of a virtual processor, and the supervisor registers with other
/// state of a Monitor in their range. `SystemRegister` names all of them.
const GUEST: usize = RANGES + RANGE_CELLS;
const EVENT_REGISTERS: usize = 4;
const ENABLE: usize = GUEST + EVENT_REGISTERS;
const USER: usize = ENABLE + 1;
const HANDLERS: usize = USER + 1;
const PROCESSOR: usize = HANDLERS + 1;
const SUPERVISOR: usize = PROCESSOR + 1;
const _: () = assert!(SUPERVISOR - GUEST <= u8::BITS as usize);
const SUPERVISOR_CELLS: usize = 128;
/// Not zero if the privilege does not permit transfers of guest registers and
/// of supervisor registers.
const GUEST_DENIED: usize = SUPERVISOR + SUPERVISOR_CELLS;
const SUPERVISOR_DENIED: usize = GUEST_DENIED + 1;
/// Not zero if the vCPU has to execute the services of the virtual machine.
const SERVICES_DENIED: usize = SUPERVISOR_DENIED + 1;
/// One if the virtual processor takes an interrupt when it enables them.
const READY: usize = SERVICES_DENIED + 1;
/// Sticky flags of USR with an enabled trap, at their positions in USR.
const FP_TRAPS: usize = READY + 1;
/// Not zero if the vCPU transfers the elements of the next packet, which is the
/// only one of its run. The packet exits with `EXPECTED`, so that the vCPU
/// learns of them.
const SERVED: usize = FP_TRAPS + 1;
/// The same for each other access of the packet. Any value besides these two is
/// the host address that the access uses.
const LENT: usize = SERVED + 1;
const EXPECTED: u64 = 1;
/// Slots with memory instructions.
const ACCESSES: usize = 2;
/// Budget at the start of the run. The packets that retired since then are
/// missing in the budget.
const START: usize = LENT + ACCESSES;
/// Value of each `Counter` at the start of the run, and its step per packet. A
/// write of PKTCOUNT changes the value and leaves its step. The step of the
/// timer is a fraction with `timer::FRACTION` bits.
const COUNTERS: usize = START + 1;
const COUNTER_CELLS: usize = 2 * Counter::ALL.len();
/// Fraction of a tick at the start of the run, and the bits of the timer.
const TIMER_PHASE: usize = COUNTERS + COUNTER_CELLS;
const TIMER_MASK: usize = TIMER_PHASE + 1;
/// All ones if the program can write PKTCOUNT, otherwise zero.
const PACKETS_WRITABLE: usize = TIMER_MASK + 1;
/// LC0 in the last iteration of the copy of a loop.
const LOOP_STOP: usize = PACKETS_WRITABLE + 1;
/// Pages that accesses of a region expect.
const STREAMS: usize = LOOP_STOP + 1;
/// Operands of chunk loops.
const ARGUMENTS: usize = (STREAMS + streams::STREAM_CELLS).next_multiple_of(2);
const ARGUMENT_CELLS: usize = 34;
/// Operands of a floating point operation that needs a call, and USR behind
/// them. The flags of an operation with a result of 64 bits replace USR.
const FLOAT: usize = ARGUMENTS + ARGUMENT_CELLS;
const FLOAT_FLAGS: usize = FLOAT + 3;
/// Address of the hardware of a Monitor, and the operands of a request to its
/// translation buffer.
const REQUEST: usize = FLOAT_FLAGS + 1;
const REQUEST_CELLS: usize = 3;
const SPILL: usize = REQUEST + REQUEST_CELLS;
const SPILL_CELLS: usize = 64;
/// Spare vector lines for exchanges between registers.
const SPARE: usize = (SPILL + SPILL_CELLS).next_multiple_of(2);
const SPARE_LINES: usize = 4;
/// Host addresses of the elements of a scatter, or zero for a disabled one.
/// The first line has the first element of every chunk of 64 bits.
const ELEMENTS: usize = SPARE + SPARE_LINES * VECTOR_CELLS;
const ELEMENT_LINES: usize = 4;
/// Data of the elements that the vCPU transfers.
const SERVED_LINE: usize = ELEMENTS + ELEMENT_LINES * VECTOR_CELLS;
/// Byte enables of a vector store to a copy.
const LENT_MASK: usize = SERVED_LINE + VECTOR_CELLS;
const FIRST: usize = LENT_MASK + VECTOR_CELLS;

/// V0..V31 and the expanded Q0..Q3 stay at the top of the frame.
const PREDICATES: usize = MAX_CELLS - 4 * VECTOR_CELLS;
const VECTORS: usize = PREDICATES - 32 * VECTOR_CELLS;

/// Translation table behind the frame. Each entry has the page address for
/// reads, the page address for writes, the difference between host and guest
/// addresses, and the page address for load-locked instructions.
const TABLE: usize = MAX_CELLS;
const TABLE_ENTRIES: usize = 256;
const TABLE_STRIDE: usize = 4;
const TABLE_READ: usize = 0;
const TABLE_WRITE: usize = 1;
const TABLE_HOST: usize = 2;
const TABLE_LOCKED: usize = 3;

/// Links to other regions behind the translation table, found by the guest
/// address of a packet. Each entry has this address, the host addresses of
/// the region's loader and of the packet, and the packets that the entry
/// takes from the budget.
const LINKS: usize = TABLE + TABLE_ENTRIES * TABLE_STRIDE;
const LINK_ENTRIES: usize = 512;
const LINK_STRIDE: usize = 4;
const LINK_PC: usize = 0;
const LINK_LOADER: usize = 1;
const LINK_CODE: usize = 2;
const LINK_CHARGE: usize = 3;
/// Copies of the memory that accesses use instead of guest memory.
const COPIES: usize = LINKS + LINK_ENTRIES * LINK_STRIDE;
const FRAME_CELLS: usize = COPIES + ACCESSES * VECTOR_CELLS;
const _: () = assert!(TABLE_ENTRIES.is_power_of_two() && LINK_ENTRIES.is_power_of_two());

// Vector lines start at a multiple of 16 bytes.
const _: () = assert!(SPARE.is_multiple_of(2) && FIRST.is_multiple_of(2) && VECTORS > FIRST);

/// Packets of one region. The table of its exits stays small enough for the
/// short branches of AArch64 in ordinary code.
const MAX_PACKETS: usize = 64;
/// Addresses that are compared with an indirect target before a region is left.
const MAX_PREDICTED: usize = 4;

const PLACEMENT: Placement = Placement {
    temporaries: Some(FIRST),
    lines: Some(VECTORS),
};

/// Accesses that a page can permit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageAccess {
    Read,
    Write,
    /// Load of a load-locked instruction.
    Locked,
}

impl PageAccess {
    /// Cell of a table entry with the page address for this access.
    fn tag(self) -> usize {
        match self {
            Self::Read => TABLE_READ,
            Self::Write => TABLE_WRITE,
            Self::Locked => TABLE_LOCKED,
        }
    }
}

/// Operation that an access belongs to, which decides what else than plain RAM
/// it can use and which exception it raises.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    /// Load or store of a scalar.
    Scalar,
    /// Load of a sequence of bytes, or store of a scalar with release
    /// semantics.
    Bytes,
    /// Memory operation, which reads its scalar before it writes it.
    Modify,
    /// `dczeroa`, whose address needs the alignment of all its bytes.
    ZeroLine,
    /// Load-locked or store-conditional instruction.
    Exclusive,
    /// Vector load or store.
    Line,
    /// Vector store of what the packet has gathered.
    GatheredLine,
    /// Element of a gather or a scatter.
    Element,
}

/// Checked access to one guest range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Probe {
    pub access: PageAccess,
    pub bytes: u32,
    /// The access needs its natural alignment, except that the address of an
    /// aligned vector has no low bits any more. A vector or an element that is
    /// not aligned may cross into the next page.
    pub aligned: bool,
    pub purpose: Purpose,
    /// Number of the access in its packet. Elements have none.
    pub slot: u8,
}

impl Probe {
    /// Low address bits that must be zero besides those of the page.
    pub fn low_bits(self) -> u32 {
        if self.aligned && self.bytes < 128 {
            self.bytes - 1
        } else {
            0
        }
    }
}

/// What an access needs that the frame does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// The page of an access.
    Page(Probe),
    /// The addresses that a gather or a scatter may use.
    Range { scatter: bool },
}

/// Access that the frame did not cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Miss {
    pub address: u32,
    pub need: Need,
    /// If the access raises an exception, it is the one of the packet. Two
    /// writes of the same register behind the access can precede it.
    pub first: bool,
}

/// Reason for the end of a region run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionExit {
    /// The next packet is not part of the region.
    Leave { pc: u32 },
    /// The budget does not cover the next group of packets.
    Budget { pc: u32 },
    /// The vCPU has to execute the packet with this index.
    Packet { index: usize, miss: Option<Miss> },
    /// The last packet has changed the mode of the processor, in which the
    /// next one has other pages and permissions. It is a `trap`, which
    /// PKTCOUNT leaves out, or a return from a handler.
    Switch { pc: u32, trap: bool },
}

/// End of native code, which `Region::result` of the region with this
/// identity explains.
#[derive(Clone, Copy, Debug)]
pub struct Stopped {
    pub identity: u16,
    exit: u32,
    /// Budget that is left, without the refund of the exit.
    left: i64,
}

/// Registers that a region reads or writes, by number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Registers {
    pub controls: u32,
    pub predicates: u8,
    pub vectors: u32,
    pub vector_predicates: u8,
    /// G0 to G3, and in bits 4 to 7 the interrupt enable, the mode, the event
    /// vectors and the number of a virtual processor.
    pub guest: u8,
    /// S registers, and in the bits without one other state of a Monitor.
    pub supervisor: u128,
    /// Counters by their position in `Counter::ALL`. Packets only change
    /// `Counter::PktCount`.
    pub counters: u8,
}

/// Register pair that advances with every packet, by the same number unless
/// it is `Timer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter {
    /// Time stamp of a virtual machine, which `vmgettime` returns.
    Time,
    /// C15:14, the processor cycles that a program can see.
    UpCycle,
    /// C19:18, the packets of the selected privileges.
    PktCount,
    /// S31:30, the processor cycles of the core.
    PCycle,
    /// C31:30, the ticks of a [`Timer`] whose period is not a whole number of
    /// packets.
    Timer,
}

impl Counter {
    pub const ALL: [Self; 5] = [
        Self::Time,
        Self::UpCycle,
        Self::PktCount,
        Self::PCycle,
        Self::Timer,
    ];

    /// Cell with the value at the start of the run.
    fn first(self) -> usize {
        COUNTERS + 2 * self as usize
    }

    /// Cell with the number that a packet adds.
    fn step(self) -> usize {
        self.first() + 1
    }

    /// The counter in a control register cell, and whether the cell has its
    /// high half.
    fn of_control(cell: usize) -> Option<(Self, bool)> {
        let counter = match cell.checked_sub(CONTROL)? {
            14 | 15 => Self::UpCycle,
            18 | 19 => Self::PktCount,
            30 | 31 => Self::Timer,
            _ => return None,
        };
        Some((counter, (cell - CONTROL) & 1 != 0))
    }
}

impl Registers {
    const ENABLE: u8 = 1 << (ENABLE - GUEST);
    /// G0 to G3 in `guest`. The others are the state of a virtual processor.
    pub const EVENT_RECORD: u8 = (1 << EVENT_REGISTERS) - 1;
    /// The S registers in `supervisor`. A cell has the value that the register
    /// has in its bank, except for two that no packet reads there: S9 selects
    /// one of two others, and S20 combines two others.
    pub const SUPERVISOR: u128 = system::FILE;
    /// Supervisor registers on which interrupts, clocks and devices depend.
    /// The owner of the frame takes them over behind every run, in front of
    /// its packets, because a clock can raise an interrupt behind the last
    /// one.
    pub const EVENTS: u128 = system::EVENTS;
    /// Supervisor registers that can change behind a run. The next one needs
    /// their new values.
    pub const VOLATILE: u128 = system::VOLATILE;

    /// The guest and supervisor registers among them.
    pub fn system(self) -> impl Iterator<Item = SystemRegister> {
        let guest = frame::bits(self.guest.into());
        let supervisor = frame::bits(self.supervisor);
        guest
            .map(SystemRegister::guest)
            .chain(supervisor.map(SystemRegister::supervisor))
    }

    pub fn counters(self) -> impl Iterator<Item = Counter> {
        frame::bits(self.counters.into()).map(|index| Counter::ALL[index])
    }

    /// Whether they include the interrupt enable of a virtual processor.
    pub fn interrupt_enable(self) -> bool {
        self.guest & Self::ENABLE != 0
    }
}

#[derive(Clone, Copy, Debug)]
enum Target {
    Leave(u32),
    Dynamic,
    Switch {
        trap: bool,
    },
    Budget(usize),
    Packet(usize),
    Miss {
        index: usize,
        need: Need,
        first: bool,
    },
}

#[derive(Clone, Copy, Debug)]
struct Exit {
    target: Target,
    /// Packets that were taken from the budget and did not retire.
    refund: u32,
}

/// Shape of a region.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Optimization of the SMIR of each packet. The recorder of a region
    /// propagates constants and numbers values itself, across packets. Other
    /// levels multiply the time of a compilation and leave its code as fast.
    pub level: OptLevel,
    /// Greatest number of packets, at most `MAX_PACKETS`.
    pub packets: usize,
    /// Check the budget before every packet instead of once per block, so a
    /// caller can stop after any packet.
    pub single: bool,
    /// Use the SIMD registers of the host for vector operations and for scalar
    /// floating point.
    pub simd: bool,
    /// Bits of the longest vector register that the code uses, if the host has
    /// it. None chooses the best for the host.
    pub blocks: Option<u16>,
    /// Scalars in memory start with their most significant byte.
    pub big_endian: bool,
    /// Other processors use the memory while the region runs, and see all
    /// accesses in the order of the packets.
    pub ordered: bool,
    pub system: System,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            level: OptLevel::O0,
            packets: MAX_PACKETS,
            single: false,
            simd: true,
            blocks: None,
            big_endian: false,
            ordered: false,
            system: System::Host,
        }
    }
}

impl Options {
    /// The vector registers for the code, or None if it uses loops.
    fn machine(self) -> Option<simd::Machine> {
        simd::Machine::select(self.blocks).filter(|_| self.simd)
    }
}

struct Entry {
    pc: u32,
    words: [Option<u32>; 4],
    offset: usize,
    /// Packets from here to the end of the block, or zero for a packet that
    /// the vCPU executes.
    charge: u32,
    vector: bool,
    switches: bool,
    loops: usize,
    reserves: bool,
    elements: Option<Elements>,
}

/// Compiled region. Guest words are only trusted while the owner knows that
/// they are unchanged.
pub struct Region {
    mapping: ExecutableMemory,
    identity: u16,
    /// Code offset where links enter.
    loader: usize,
    entries: Vec<Entry>,
    /// The lowest and the highest address of a packet.
    span: RangeInclusive<u32>,
    exits: Vec<Exit>,
    used: Registers,
    changed: Registers,
    code_bytes: usize,
}

/// Source of guest code. None if a packet cannot be fetched.
pub type Fetch<'a> = &'a mut dyn FnMut(u32) -> Option<[Option<u32>; 4]>;

impl Region {
    /// Compile the packets that are reachable from `pc`. The registers only
    /// predict indirect branches, loop starts and the order of lanes in
    /// permutations. The owner chooses an identity that no other region in the same
    /// frame's links has.
    pub fn compile(
        isa: HexagonIsa,
        pc: u32,
        registers: &HexagonRegisters,
        options: Options,
        identity: u16,
        fetch: Fetch<'_>,
    ) -> Option<Self> {
        let options = Options {
            packets: options.packets.min(MAX_PACKETS),
            ..options
        };
        let mut nodes = form::form(isa, pc, registers, options, fetch);
        // A region that starts with a callout has no code of its own.
        nodes.first()?.packet.as_ref()?;
        let mut copies = loops::copies(&nodes, isa, options, registers);
        let heads = heads(&nodes, &indices(&nodes), options.single);
        amounts::copies(&nodes, &heads, (isa, options), registers, &mut copies);
        loop {
            let mut code = CodeBuffer::new();
            let assembly = Assembly::new(&nodes, &copies, options.single, identity);
            #[cfg(target_arch = "x86_64")]
            let result = assembly.run(&mut x86_64::Emitter::new(&mut code, options.ordered));
            #[cfg(target_arch = "aarch64")]
            let result = assembly.run(&mut aarch64::Emitter::new(&mut code, options.ordered));
            match result {
                Ok(assembled) => {
                    let mapping = ExecutableMemory::new(code.as_slice()).ok()?;
                    return Some(assembled.finish(mapping, code.len(), &nodes));
                }
                Err(Limit::Packet(index)) => {
                    nodes[index].packet = None;
                    nodes.first()?.packet.as_ref()?;
                    copies.retain(|copied| !copied.packets.contains(&index));
                }
                Err(Limit::Copy(index)) => {
                    copies.retain(|copied| copied.packets.start != index);
                }
                Err(Limit::Code) if !copies.is_empty() => copies.clear(),
                Err(Limit::Code) => {
                    let limit = nodes.len() / 2;
                    if limit == 0 {
                        return None;
                    }
                    nodes.truncate(limit);
                }
            }
        }
    }

    /// Index of the packet at `pc`.
    pub fn index(&self, pc: u32) -> Option<usize> {
        // Handlers of events usually have other addresses.
        if !self.span.contains(&pc) {
            return None;
        }
        self.entries.iter().position(|entry| entry.pc == pc)
    }

    /// Whether the vCPU has to execute the packet.
    pub fn callout(&self, index: usize) -> bool {
        self.entries[index].charge == 0
    }

    /// Whether the packet can end the region with `RegionExit::Switch`.
    pub fn switches(&self, index: usize) -> bool {
        self.entries[index].switches
    }

    /// Packets that take their part of the budget together with this native
    /// one. `enter` needs a budget for the rest of them.
    pub fn block(&self, index: usize) -> Range<usize> {
        let charge = |index: usize| self.entries[index].charge;
        let mut start = index;
        while start != 0 && charge(start - 1) == charge(start) + 1 {
            start -= 1;
        }
        start..index + charge(index) as usize
    }

    /// Whether the packet has HVX instructions.
    pub fn vector(&self, index: usize) -> bool {
        self.entries[index].vector
    }

    /// Number of vector operations of the packet that run as loops over
    /// 64-bit cells, because they have no code for SIMD registers.
    pub fn loops(&self, index: usize) -> usize {
        self.entries[index].loops
    }

    /// Whether the packet changes a native reservation or tests its stores
    /// against one.
    pub fn reserves(&self, index: usize) -> bool {
        self.entries[index].reserves
    }

    pub fn pc(&self, index: usize) -> u32 {
        self.entries[index].pc
    }

    pub fn words(&self, index: usize) -> &[Option<u32>; 4] {
        &self.entries[index].words
    }

    pub fn packets(&self) -> impl Iterator<Item = (u32, &[Option<u32>; 4])> {
        self.entries.iter().map(|entry| (entry.pc, &entry.words))
    }

    pub fn used(&self) -> Registers {
        self.used
    }

    pub fn changed(&self) -> Registers {
        self.changed
    }

    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    /// Execute from the packet with the given index, and in the regions that
    /// the frame links. None if the budget does not even cover the first
    /// block. Nothing ran in that case. The greatest budget is `MAX_RUN`.
    pub fn enter(&self, frame: &mut RegionFrame, index: usize, budget: u32) -> Option<Stopped> {
        assert!(budget <= MAX_RUN);
        let entry = &self.entries[index];
        if entry.charge == 0 || entry.charge > budget {
            return None;
        }
        let initial = i64::from(budget - entry.charge);
        frame.cells_mut()[START] = budget.into();
        // SAFETY: the region owns the code, and the entry offset is one of
        // its packet starts. All frame accesses use checked cells below
        // FRAME_CELLS. Guest accesses only use the pages of the frame's
        // table, which its owner has declared accessible, and transfers only
        // use its links, which name live code.
        let end = unsafe {
            self.mapping
                .run_hexagon_region(frame.cells_mut(), entry.offset, initial)
        };
        Some(Stopped {
            identity: (end >> 32) as u16,
            exit: end as u32,
            left: frame.cell(BUDGET) as i64,
        })
    }

    /// Execute like `enter` on a frame without links to other regions.
    /// Returns the number of retired packets, at most `budget`.
    pub fn run(
        &self,
        frame: &mut RegionFrame,
        index: usize,
        budget: u32,
    ) -> Option<(u32, RegionExit)> {
        let stopped = self.enter(frame, index, budget)?;
        Some(self.result(frame, stopped, budget))
    }

    /// Retired packets and the reason for the end of a run that stopped in
    /// this region. `budget` is the one that `enter` received.
    pub fn result(&self, frame: &RegionFrame, stopped: Stopped, budget: u32) -> (u32, RegionExit) {
        assert_eq!(stopped.identity, self.identity, "region of an exit");
        let exit = self.exits[stopped.exit as usize];
        let left = stopped.left + i64::from(exit.refund);
        let retired = u32::try_from(i64::from(budget) - left).expect("packet budget");
        let reason = match exit.target {
            Target::Leave(pc) => RegionExit::Leave { pc },
            Target::Dynamic => RegionExit::Leave {
                pc: frame.cell(NEXT_PC) as u32,
            },
            Target::Switch { trap } => RegionExit::Switch {
                pc: frame.cell(NEXT_PC) as u32,
                trap,
            },
            Target::Budget(index) => RegionExit::Budget {
                pc: self.entries[index].pc,
            },
            Target::Packet(index) => RegionExit::Packet { index, miss: None },
            Target::Miss { index, need, first } => RegionExit::Packet {
                index,
                miss: Some(Miss {
                    address: frame.cell(MISS) as u32,
                    need,
                    first,
                }),
            },
        };
        (retired, reason)
    }
}

enum Limit {
    /// The packet needs more registers or cells than a region has.
    Packet(usize),
    /// The same for the copy of the loop that starts with this packet, or for
    /// the check in front of it.
    Copy(usize),
    /// A branch cannot span the code.
    Code,
}

struct Assembled {
    identity: u16,
    loader: usize,
    offsets: Vec<usize>,
    charges: Vec<u32>,
    exits: Vec<Exit>,
}

impl Assembled {
    fn finish(self, mapping: ExecutableMemory, code_bytes: usize, nodes: &[Node]) -> Region {
        let (used, changed) = form::registers(nodes);
        let addresses = nodes.iter().map(|node| node.pc);
        let lowest = addresses.clone().min().unwrap_or_default();
        let highest = addresses.max().unwrap_or_default();
        let entries = nodes
            .iter()
            .zip(self.offsets)
            .zip(self.charges)
            .map(|((node, offset), charge)| Entry {
                pc: node.pc,
                words: node.words,
                offset,
                charge,
                vector: node.vector,
                switches: (node.packet.as_ref()).is_some_and(|packet| packet.flow.switches()),
                loops: node.packet.as_ref().map_or(0, Packet::loops),
                reserves: node.reserved || node.reserves(),
                elements: node.packet.as_ref().and_then(Packet::elements),
            })
            .collect();
        Region {
            mapping,
            identity: self.identity,
            loader: self.loader,
            entries,
            span: lowest..=highest,
            exits: self.exits,
            used,
            changed,
            code_bytes,
        }
    }
}

fn indices(nodes: &[Node]) -> HashMap<u32, usize> {
    let indices = nodes.iter().enumerate();
    indices.map(|(index, node)| (node.pc, index)).collect()
}

/// Address of the packet behind this one if its code can continue there.
fn follows(nodes: &[Node], index: usize) -> Option<u32> {
    nodes.get(index + 1).map(|node| node.pc)
}

/// Whether each packet is the first one of a block.
fn heads(nodes: &[Node], indices: &HashMap<u32, usize>, single: bool) -> Vec<bool> {
    let mut heads = vec![single; nodes.len()];
    heads[0] = true;
    for (index, node) in nodes.iter().enumerate() {
        let direct = match &node.packet {
            Some(packet) => {
                packet.flow.targets(&mut |pc, predicted| {
                    if let Some(&target) = indices.get(&pc)
                        && (predicted || Some(pc) != follows(nodes, index))
                    {
                        heads[target] = true;
                    }
                });
                matches!(packet.flow, Flow::Constant(pc) if Some(pc) == follows(nodes, index))
            }
            None => {
                heads[index] = true;
                false
            }
        };
        if !direct && index + 1 < heads.len() {
            heads[index + 1] = true;
        }
    }
    heads
}

/// Code layout of the formed packets.
struct Assembly<'a> {
    nodes: &'a [Node],
    copies: &'a [Copied],
    index: HashMap<u32, usize>,
    /// Every packet is a block of its own.
    single: bool,
    identity: u16,
}

struct Exits<'a> {
    index: &'a HashMap<u32, usize>,
    heads: Vec<Option<Label>>,
    /// The current packet can leave a native reservation behind. The next
    /// region would not test its stores, so the vCPU takes over.
    reserves: bool,
    leaves: Vec<(u32, bool, Label)>,
    exits: Vec<Exit>,
    link: Label,
    epilogue: Label,
}

impl Exits<'_> {
    fn number(&mut self, target: Target, refund: u32) -> u32 {
        self.exits.push(Exit { target, refund });
        self.exits.len() as u32 - 1
    }
}

impl Links for Exits<'_> {
    fn destination<M: Machine>(&mut self, machine: &mut M, pc: u32) -> Label {
        if let Some(label) = self.index.get(&pc).and_then(|&index| self.heads[index]) {
            return label;
        }
        let same = |leaf: &&(u32, bool, Label)| (leaf.0, leaf.1) == (pc, self.reserves);
        if let Some(&(_, _, label)) = self.leaves.iter().find(same) {
            return label;
        }
        let label = machine.label();
        self.leaves.push((pc, self.reserves, label));
        label
    }

    fn leave<M: Machine>(&mut self, machine: &mut M) {
        let number = self.number(Target::Dynamic, 0);
        if self.reserves {
            machine.exit(number, self.epilogue);
        } else {
            machine.leave(number, None, self.link);
        }
    }

    fn switch<M: Machine>(&mut self, machine: &mut M, trap: bool) {
        let number = self.number(Target::Switch { trap }, 0);
        machine.exit(number, self.epilogue);
    }
}

/// Code of the packets that has been emitted, and what its rest needs.
struct Body<'a, M: Machine> {
    machine: &'a mut M,
    exits: Exits<'a>,
    pins: &'a HashMap<usize, Phys>,
    /// Rare code with the packet that it belongs to and the packets that an
    /// exit gives back to the budget.
    rare: Vec<(usize, u32, Cold)>,
    exhausted: Vec<(Label, usize, u32)>,
    request: Option<Label>,
    /// Copies of cells that the last packet left in registers.
    copies: Vec<CellCopy>,
}

impl<M: Machine> Body<'_, M> {
    /// Take the packets of a block from the budget.
    fn charge(&mut self, index: usize, count: u32) {
        let label = self.machine.label();
        self.machine.charge(count, label);
        self.exhausted.push((label, index, count));
    }

    /// Emit a packet, with `left` packets from it to the end of its block.
    fn emit(
        &mut self,
        packet: &Packet,
        (index, left): (usize, u32),
        next: Option<u32>,
        wanted: &Wanted,
        rescue: Rescue,
    ) -> Option<()> {
        let copies = std::mem::take(&mut self.copies);
        let mut emission = Emission::new(self.machine, packet, left, self.pins, &copies, wanted);
        emission.request = self.request;
        emission.rescue = rescue;
        emission.emit(&mut self.exits, next)?;
        self.request = emission.request;
        self.copies = emission.copies();
        let stubs = emission.cold.into_iter();
        self.rare.extend(stubs.map(|stub| (index, left, stub)));
        Some(())
    }
}

impl<'a> Assembly<'a> {
    fn new(nodes: &'a [Node], copies: &'a [Copied], single: bool, identity: u16) -> Self {
        Self {
            single,
            identity,
            nodes,
            copies,
            index: indices(nodes),
        }
    }

    /// Number of packets that share one budget check, by first packet.
    fn blocks(&self, heads: &[bool]) -> Vec<(usize, u32)> {
        let mut blocks = Vec::with_capacity(self.nodes.len());
        let mut start = 0;
        for index in 0..self.nodes.len() {
            if heads[index] {
                start = index;
            }
            blocks.push((start, 0));
        }
        for index in 0..blocks.len() {
            let start = blocks[index].0;
            blocks[start].1 += 1;
        }
        for index in 0..blocks.len() {
            blocks[index].1 = blocks[blocks[index].0].1;
        }
        blocks
    }

    /// Emit the check in front of a loop or a block and its copy. The code of
    /// the packets themselves follows.
    fn emit_copy<M: Machine>(
        &self,
        body: &mut Body<'_, M>,
        copied: &Copied,
        heads: &[bool],
        blocks: &[(usize, u32)],
        entries: &[Label],
    ) -> Option<()> {
        let range = copied.packets.clone();
        let nodes = &self.nodes[range.clone()];
        let first = nodes[0].pc;
        let labels = [(); 2].map(|()| body.machine.label());
        let [original, copy] = labels;
        body.exits.reserves = false;
        let position = body.machine.position();
        positions::note(position, Position::Instruction(first.into()));
        let rescue = Rescue::Loop(original);
        let (copies, wanted) = if copied.repeats {
            emit::carry::wanted_in_loop::<M>(&copied.copy, body.pins)
        } else {
            let packets = copied.copy.iter().map(Some);
            let wanted = emit::carry::wanted(packets, &heads[range.clone()], body.pins);
            (Vec::new(), wanted)
        };
        let last = wanted.last().expect("a copy has packets");
        body.emit(&copied.check, (range.start, 0), Some(first), last, rescue)?;
        if copied.repeats {
            emit::carry::arrange(body.machine, &body.copies, &copies);
            body.copies.clone_from(&copies);
        }

        body.machine.bind(copy);
        for (number, packet) in copied.copy.iter().enumerate() {
            let index = range.start + number;
            let (start, count) = blocks[index];
            if number != 0 {
                let position = body.machine.position();
                positions::note(position, Position::Instruction(nodes[number].pc.into()));
            }
            if heads[index] {
                body.charge(index, count);
            }
            let left = count - (index - start) as u32;
            // The last packet of a loop continues at the first one.
            let next = match nodes.get(number + 1) {
                Some(node) => Some(node.pc),
                None => copied.repeats.then_some(first),
            };
            let rescue = match copied.repeats {
                true => Rescue::Packet(entries[index]),
                false => Rescue::Nowhere,
            };
            body.emit(packet, (index, left), next, &wanted[number], rescue)?;
        }
        let left = std::mem::take(&mut body.copies);
        if copied.repeats {
            emit::carry::arrange(body.machine, &left, &copies);
            body.machine.jump(copy);
        }
        body.machine.bind(original);
        Some(())
    }

    fn run<M: Machine>(&self, machine: &mut M) -> Result<Assembled, Limit> {
        let heads = heads(self.nodes, &self.index, self.single);
        let blocks = self.blocks(&heads);
        let pins = form::pins(self.nodes, self.copies, &self.index, M::PINNED);
        let (_, changed) = form::registers(self.nodes);
        let mut loaded: Vec<(Phys, usize)> = pins.iter().map(|(&cell, &pin)| (pin, cell)).collect();
        loaded.sort_unstable();
        let stored: Vec<_> = loaded
            .iter()
            .copied()
            .filter(|&(_, cell)| form::changes(&changed, self.nodes, cell))
            .collect();

        let lines = u64::from(changed.vector_predicates) << 32 | u64::from(changed.vectors);
        let loader = machine.prologue(&loaded, lines);
        let epilogue = machine.label();
        let link = machine.label();
        let exits = Exits {
            index: &self.index,
            heads: heads
                .iter()
                .map(|&head| head.then(|| machine.label()))
                .collect(),
            reserves: false,
            leaves: Vec::new(),
            exits: Vec::new(),
            link,
            epilogue,
        };
        let mut body = Body {
            machine,
            exits,
            pins: &pins,
            rare: Vec::new(),
            exhausted: Vec::new(),
            request: None,
            copies: Vec::new(),
        };
        let mut offsets = Vec::with_capacity(self.nodes.len());
        let mut charges = Vec::with_capacity(self.nodes.len());
        let packets = self.nodes.iter().map(|node| node.packet.as_ref());
        let wanted = emit::carry::wanted(packets, &heads, &pins);
        let entries: Vec<Label> = self.nodes.iter().map(|_| body.machine.label()).collect();
        // Entries that have to load copies of cells for their packet.
        let mut loads = Vec::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let (start, count) = blocks[index];
            if let Some(label) = body.exits.heads[index] {
                body.machine.bind(label);
            }
            if let Some(copied) = (self.copies.iter()).find(|copied| copied.packets.start == index)
            {
                self.emit_copy(&mut body, copied, &heads, &blocks, &entries)
                    .ok_or(Limit::Copy(index))?;
            }
            let position = body.machine.position();
            positions::note(position, Position::Instruction(node.pc.into()));
            if heads[index] && node.packet.is_some() {
                body.charge(index, count);
            }
            offsets.push(body.machine.position());
            let Some(packet) = &node.packet else {
                charges.push(0);
                let number = body.exits.number(Target::Packet(index), 0);
                body.machine.exit(number, epilogue);
                continue;
            };
            let left = count - (index - start) as u32;
            charges.push(left);
            body.exits.reserves = node.reserves();
            if body.copies.is_empty() {
                body.machine.bind(entries[index]);
            } else {
                let label = body.machine.label();
                body.machine.bind(label);
                loads.push((index, label, body.copies.clone()));
            }
            let next = follows(self.nodes, index);
            body.emit(packet, (index, left), next, &wanted[index], Rescue::Nowhere)
                .ok_or(Limit::Packet(index))?;
        }
        let Body {
            machine,
            mut exits,
            rare,
            exhausted,
            request,
            ..
        } = body;
        positions::note(machine.position(), Position::Cold);
        let mut function = None;
        for (index, refund, stub) in rare {
            let number = |miss| {
                let target = match miss {
                    Some((need, first)) => Target::Miss { index, need, first },
                    None => Target::Packet(index),
                };
                exits.number(target, refund)
            };
            emit::cold(machine, stub, epilogue, &mut function, number);
        }
        for (index, label, copies) in loads {
            machine.bind(entries[index]);
            offsets[index] = machine.position();
            for (register, cell) in copies {
                machine.load_cell(register, cell);
            }
            machine.jump(label);
        }
        let functions = [
            (function, FLOAT, super::float::evaluate as *const ()),
            (request, REQUEST, system::request as *const ()),
        ];
        for (label, arguments, callee) in functions {
            if let Some(label) = label {
                machine.bind(label);
                machine.function(arguments, callee);
            }
        }
        for (label, index, refund) in exhausted {
            machine.bind(label);
            let number = exits.number(Target::Budget(index), refund);
            machine.exit(number, epilogue);
        }
        for (pc, reserves, label) in std::mem::take(&mut exits.leaves) {
            machine.bind(label);
            let number = exits.number(Target::Leave(pc), 0);
            if reserves {
                machine.exit(number, epilogue);
            } else {
                machine.leave(number, Some(pc), link);
            }
        }
        machine.ends(&stored, self.identity, link, epilogue);
        machine.finish().ok_or(Limit::Code)?;
        Ok(Assembled {
            identity: self.identity,
            loader,
            offsets,
            charges,
            exits: exits.exits,
        })
    }
}
