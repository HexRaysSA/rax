//! Hot packets run as regions with their branches and hardware loops. This
//! module decides when to compile one, runs it, and moves the registers
//! between the vCPU and the region frame. `code` keeps the compiled code
//! equal to guest memory, and `space` keeps what was found out about the
//! address spaces of the guest.
//!
//! A region stops in front of every packet it cannot complete. If its accesses
//! need more than the table of pages has, the vCPU does them and runs the
//! packet `alone`. It also raises the exception of an access and executes a
//! system instruction by itself. Any other packet runs through the ordinary
//! packet transaction, which owns devices, debugger stops and all other
//! exceptions.
use super::Cache;
use crate::cpu::{HexagonVcpu, Service};
use crate::decode::MemWidth;
use crate::hvm::mmu::AddressSpace;
use rax_contracts::VcpuExit;
use rax_core::error::{Error, MemoryAccessKind, Result};
use rax_core::stops::StopRanges;
use rax_memory::atomic_ram;
use rax_memory::code_pages::CodePageDirectory;
use rax_memory::reservations;
use rax_smir::lower::cross::hexagon::region::{
    Counter, MAX_RUN, Miss, Need, Options, PAGE, PageAccess, Probe, Purpose, Region, RegionExit,
    RegionFrame, Registers, SystemRegister,
};
use rax_state::hexagon::HexagonRegisters;
use std::collections::HashMap;
use std::sync::Arc;

mod accesses;
mod alone;
mod code;
mod elements;
mod faults;
mod group;
mod space;
mod verify;

use alone::Alone;
use code::{Check, CodePage, Compiled};
use group::Turn;
pub(super) use space::Descriptor;
use space::{Lines, Mapping, SPACES, Space, View};

/// Visits of an address before its region is compiled. The compilation takes
/// as long as the vCPU needs for about ten executions of the same packets.
pub(super) const HOT_REGION: u8 = 12;
/// Limits that end inside of a block before its tail is compiled. The vCPU
/// needs longer for one packet of a tail than the compiler.
const HOT_TAIL: u8 = 2;
const CAPACITY: usize = 4096;
/// Addresses with a slot before those without code are forgotten.
const SLOTS: usize = 1 << 17;
/// Pages that one packet can be missing before the vCPU takes over. Two
/// accesses can evict each other from the table.
const MISSES: u32 = 4;
/// Packets in native code before the vCPU looks at what other threads did. In
/// the meantime they can post interrupts, store to code, change page tables
/// and create CPUs. A thread that needs an answer waits for the end of such a
/// run, which takes some microseconds.
const QUANTUM: u64 = 1 << 14;
const _: () = assert!(QUANTUM <= MAX_RUN as u64);
/// USR.PCGME, which lets PKTCOUNT count the packets of guest mode.
const PCGME: u32 = 1 << 11;
/// S20 among the supervisor registers. It has the pending interrupts.
const IPENDAD: u32 = 1 << 20;

/// Position of a packet in the compiled regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Position {
    region: usize,
    packet: usize,
}

/// Guest address of a packet and host address of its page. Two processes can
/// have different code at the same guest address.
type Place = (u32, usize);

enum Slot {
    Cold(u8),
    Compiled(Position),
    /// Only the vCPU can execute the packet with these words.
    Rejected {
        words: [Option<u32>; 4],
        service: Option<Service>,
    },
}

pub(super) struct Regions {
    /// The address space in use, and earlier ones.
    pub(super) space: Box<Space>,
    others: Vec<Box<Space>>,
    slots: HashMap<Place, Slot>,
    /// A block takes the budget for all of its packets at once. A limit that
    /// ends inside of a block continues in its tail, which is another region
    /// with the same packets that can stop behind each of them.
    tails: HashMap<Place, Slot>,
    compiled: Vec<Option<Compiled>>,
    directory: Arc<CodePageDirectory>,
    pages: HashMap<usize, CodePage>,
    /// State of the directory at the last refresh.
    epoch: u64,
    /// Changes with a store to a page with compiled code.
    code: u64,
    /// The last generation and selection of a space.
    generation: u64,
    selection: u64,
    /// Changes at every call of `run`. The host can write to guest memory
    /// between two calls without a report. With `foreign` memory, it changes
    /// behind every packet that the vCPU executes.
    slice: u64,
    /// Other CPUs can access the memory while a region runs. The code of the
    /// regions then keeps the order of the packets, and a store pointer is
    /// only valid between `Monitor::begin_direct_stores` and
    /// `Monitor::end_direct_stores`.
    shared: bool,
    /// Some of these CPUs have another map of the memory. Another directory
    /// counts their stores.
    foreign: bool,
    /// `HexagonVcpu::memory_users` when `shared` was found out.
    users: usize,
    /// Regions may have pointers for stores.
    stores: bool,
    /// The frame holds the current scalar registers.
    loaded: bool,
    /// Vector registers of the frame that equal the vCPU's or are newer.
    vectors: Registers,
    /// The same for guest and supervisor registers.
    system: Registers,
    changed: Registers,
    /// This CPU marked a page since the flag was taken.
    marked: bool,
    turn: Turn,
}

/// How the packet at the PC can run.
enum Start {
    Region(Position),
    /// Only the vCPU can execute it, with this function if it has one.
    Packet(Option<Service>),
    /// It was not executed often enough, or its fetch has an effect.
    Cold,
}

/// Why compiled code stopped.
enum Stop {
    /// Continue at the PC with any means.
    Again,
    /// The vCPU executes this packet. The region may continue behind it.
    Packet(Position),
    /// The same, but this access of the packet may have an exception.
    Access(Position, Miss),
    /// The packet has this exception.
    Fault(Position, Error),
    /// The vCPU has to fetch the packet again before it executes it.
    Fetch(Position),
}

impl Regions {
    pub(super) fn new(cpu: &HexagonVcpu) -> Self {
        let directory = CodePageDirectory::for_memory(&cpu.mem);
        let mut regions = Self {
            space: Box::new(Space::new(0)),
            others: Vec::new(),
            slots: HashMap::new(),
            tails: HashMap::new(),
            compiled: Vec::new(),
            pages: HashMap::new(),
            epoch: directory.smc_epoch(),
            directory,
            code: 1,
            generation: 0,
            selection: 0,
            slice: 1,
            shared: true,
            foreign: false,
            users: 0,
            stores: false,
            loaded: false,
            vectors: Registers::default(),
            system: Registers::default(),
            changed: Registers::default(),
            marked: false,
            turn: Turn::default(),
        };
        regions.space.follow(Mapping::of(cpu), cpu.hardware());
        if !cpu.shares_core() {
            regions.observe(cpu);
        }
        regions
    }

    fn spaces(&mut self) -> impl Iterator<Item = &mut Space> {
        std::iter::once(&mut *self.space).chain(self.others.iter_mut().map(|space| &mut **space))
    }

    pub(super) fn stores(&self) -> bool {
        self.stores
    }

    /// Whether the page holds compiled code or page tables, for any CPU.
    pub(super) fn watched(&self, host: usize) -> bool {
        self.directory.is_code_page(host)
    }

    pub(super) fn shared(&self) -> bool {
        self.shared
    }

    /// Let changes of these words drop the translation of `page` for data or
    /// instructions. Returns false if one of them has changed already.
    pub(super) fn watch(
        &mut self,
        cpu: &HexagonVcpu,
        page: u32,
        code: bool,
        descriptors: &[Descriptor],
    ) -> bool {
        let shared = self.shared;
        let mut marked = Vec::new();
        let announce = |host| {
            if shared {
                cpu.end_direct_stores_to(host);
            }
            marked.push(host);
        };
        let unchanged = (self.space).watch(page, code, descriptors, &self.directory, announce);
        for host in marked {
            self.keep_stores_away(host);
        }
        unchanged
    }

    /// Send the stores to a page that was just marked to the vCPU.
    fn keep_stores_away(&mut self, host: usize) {
        for space in self.spaces() {
            space.frame.remove_writable_page(host);
        }
        self.marked = true;
    }

    fn stop_stores(&mut self) {
        for space in self.spaces() {
            space.frame.clear_writable_pages();
        }
    }

    /// Let regions continue at this packet without a return to the vCPU. The
    /// caller has just found that the region can run, and its registers are
    /// in the frame. Returns whether the link is new.
    fn link(&mut self, at: Position) -> bool {
        let compiled = self.compiled[at.region].as_ref().expect("live region");
        // SAFETY: `remove` drops the links before the region. A new
        // generation of the space compares the linked code with guest memory
        // or drops the links, and `stage` brings the vector registers of all
        // linked regions into the frame before each run.
        let new = unsafe { self.space.frame.insert_link(&compiled.region, at.packet) };
        if new {
            self.space.note_link(compiled, at.packet);
        }
        new
    }

    /// Compare the code of all linked regions with what the vCPU would fetch.
    /// Returns false if one of them may have changed.
    fn renew_links(&mut self, cpu: &HexagonVcpu) -> bool {
        if cpu.hardware().is_some() {
            return self.space.linked_lines == Some(cpu.instruction_cache_version());
        }
        let pages = std::mem::take(&mut self.space.linked_pages);
        let current = pages.iter().all(|page| {
            cpu.code_page(page.address, self) == Some(page.host)
                && self.read_code_page(page.host).version == page.version
        });
        self.space.linked_pages = pages;
        current
    }

    /// The vCPU may have changed vector registers.
    fn forget_vectors(&mut self) {
        self.vectors = Registers::default();
    }

    fn start_slice(&mut self, cpu: &HexagonVcpu) {
        self.slice += 1;
        self.forget_vectors();
        // A thread of a core does this in each of its turns.
        if !cpu.shares_core() {
            self.observe(cpu);
        }
        if cfg!(windows) {
            // The host can change the protection of guest pages.
            self.clear_spaces();
        }
    }

    /// Find out who else can access the memory.
    fn observe(&mut self, cpu: &HexagonVcpu) {
        // Read the number first, so that a CPU that comes later changes it.
        self.users = cpu.memory_users();
        let shared = !cpu.has_private_memory(std::iter::empty());
        // The monitor of a CPU with shared memory knows about write watches.
        self.share(cpu, shared, shared || !reservations::write_watches_active());
    }

    fn share(&mut self, cpu: &HexagonVcpu, shared: bool, stores: bool) {
        self.foreign = shared && cpu.has_foreign_stores();
        if self.shared != shared {
            // The code keeps another memory order. A new CPU does not know
            // which pages have code or page tables, and this one has pointers
            // that nobody can take back.
            self.clear();
            self.clear_spaces();
            self.shared = shared;
        }
        if self.stores && !stores {
            self.stop_stores();
        }
        self.stores = stores;
    }

    fn clear_spaces(&mut self) {
        let Self {
            space,
            others,
            directory,
            ..
        } = self;
        for space in std::iter::once(space).chain(others) {
            space.reset(directory);
        }
    }

    /// Continue in the space for the mapping of `cpu`.
    fn select(&mut self, cpu: &HexagonVcpu) {
        let mapping = Mapping::of(cpu);
        if !self.space.has(&mapping) {
            // Each space has a frame of its own, and a thread of a Monitor
            // may use another vector context.
            self.forget_vectors();
            self.selection += 1;
            self.space.left = self.selection;
            let index = match self.others.iter().position(|space| space.has(&mapping)) {
                Some(index) => index,
                None if self.others.len() < SPACES - 1 => {
                    let index = self.others.len();
                    self.others.push(Box::new(Space::new(index + 1)));
                    index
                }
                None => {
                    let index = (0..self.others.len())
                        .min_by_key(|&index| self.others[index].left)
                        .expect("other spaces");
                    self.others[index].reset(&self.directory);
                    index
                }
            };
            std::mem::swap(&mut self.space, &mut self.others[index]);
        }
        self.space.follow(mapping, cpu.hardware());
    }

    /// Take over the effects of a packet that the vCPU executed.
    fn refresh(&mut self, cpu: &HexagonVcpu) {
        if !cpu.shares_core() && self.users != cpu.memory_users() {
            self.observe(cpu);
        }
        self.select(cpu);
        if self.foreign {
            // The packet can be an `isync` behind a store that nobody has
            // reported. The next region compares all code and page tables.
            self.slice += 1;
        }
        let epoch = self.directory.smc_epoch();
        if epoch != self.epoch {
            self.epoch = epoch;
            self.count_code_stores();
        }
        let view = View {
            slice: self.slice,
            stores: epoch,
            code: self.code,
            cache: cpu.instruction_cache_version(),
        };
        if self.space.update(view, &self.directory) {
            self.generation += 1;
            if !self.space.start_generation(self.generation) || !self.renew_links(cpu) {
                self.space.drop_links();
            }
        }
        let reserved = cpu.reserved_bytes();
        if let Some((host, _)) = reserved {
            self.space.frame.remove_writable_page(host);
        }
        // Stores of other CPUs do not end a reservation in the frame.
        let locks = self.stores && !self.shared && reserved.is_none();
        self.space.frame.admit_locks(locks);
        self.space.frame.set_fp_traps(cpu.fp_traps());
    }

    fn count_code_stores(&mut self) {
        let mut written = false;
        for (&host, page) in &mut self.pages {
            let writes = self.directory.page_write_epoch(host);
            written |= std::mem::replace(&mut page.writes, writes) != writes;
        }
        self.code += u64::from(written);
    }

    fn position(&mut self, pc: u32) -> Option<Position> {
        if let Some((address, position)) = *self.space.recent(pc)
            && address == pc
        {
            return Some(position);
        }
        let host = self.space.code_page(pc & !(PAGE - 1))?;
        let Some(&Slot::Compiled(position)) = self.slots.get(&(pc, host)) else {
            return None;
        };
        *self.space.recent(pc) = Some((pc, position));
        Some(position)
    }

    /// Publish a compiled region. Returns the position of its first packet. Its
    /// first use compares it with memory, because other CPUs can have stored
    /// to the code before they noticed it.
    fn insert(&mut self, cpu: &HexagonVcpu, compiled: Compiled) -> Position {
        for page in &compiled.pages {
            let writes = self.directory.mark_code_page(page.host, None);
            if self.shared {
                cpu.end_direct_stores_to(page.host);
            }
            let known = self
                .pages
                .entry(page.host)
                .or_insert_with(|| CodePage::new(writes));
            known.regions += 1;
            for (address, _) in compiled.words() {
                if address & !(PAGE - 1) == page.address {
                    known.add_code((address % PAGE) as usize / 4);
                }
            }
            self.keep_stores_away(page.host);
        }
        if self.slots.len() >= SLOTS {
            self.slots
                .retain(|_, slot| matches!(slot, Slot::Compiled(_)));
        }
        let region = self.compiled.len();
        for (packet, (pc, _)) in compiled.region.packets().enumerate() {
            let position = Position { region, packet };
            let place = (pc, compiled.host(pc));
            if compiled.tail {
                self.tails.insert(place, Slot::Compiled(position));
                continue;
            }
            let slot = self.slots.entry(place).or_insert(Slot::Cold(0));
            // Only the first packet replaces a position in another region.
            if packet == 0 || !matches!(slot, Slot::Compiled(_)) {
                *slot = Slot::Compiled(position);
                for space in self.spaces() {
                    *space.recent(pc) = None;
                }
            }
        }
        self.compiled.push(Some(compiled));
        Position { region, packet: 0 }
    }

    fn remove(&mut self, region: usize) {
        for space in self.spaces() {
            space.drop_links();
        }
        let Some(compiled) = self.compiled[region].take() else {
            return;
        };
        for page in &compiled.pages {
            self.directory.unmark_code_page(page.host);
            if let Some(known) = self.pages.get_mut(&page.host) {
                known.regions -= 1;
                if known.regions == 0 {
                    self.pages.remove(&page.host);
                }
            }
        }
        let slots = if compiled.tail {
            &mut self.tails
        } else {
            &mut self.slots
        };
        for (pc, _) in compiled.region.packets() {
            let place = (pc, compiled.host(pc));
            if matches!(slots.get(&place), Some(Slot::Compiled(at)) if at.region == region) {
                slots.remove(&place);
            }
        }
        for (pc, _) in compiled.region.packets() {
            for space in self.spaces() {
                *space.recent(pc) = None;
            }
        }
    }

    /// Remove all regions that contain the packet at this address.
    fn remove_packet(&mut self, pc: u32) {
        for region in 0..self.compiled.len() {
            let compiled = self.compiled[region].as_ref();
            if compiled.is_some_and(|compiled| compiled.region.index(pc).is_some()) {
                self.remove(region);
            }
        }
    }

    pub(super) fn clear(&mut self) {
        for region in 0..self.compiled.len() {
            self.remove(region);
        }
        self.compiled.clear();
        self.slots.clear();
        self.tails.clear();
    }

    /// Copy the registers of user programs into the frame that `region` uses.
    fn stage(&mut self, registers: &HexagonRegisters, region: usize) {
        if !self.loaded {
            self.space.frame.load(registers);
            self.loaded = true;
        }
        let used = self.region(region).used();
        let linked = self.space.linked_uses;
        let missing = Registers {
            vectors: (used.vectors | linked.vectors) & !self.vectors.vectors,
            vector_predicates: (used.vector_predicates | linked.vector_predicates)
                & !self.vectors.vector_predicates,
            ..Registers::default()
        };
        if missing != Registers::default() {
            self.space.frame.load_vectors(registers, missing);
            self.vectors.vectors |= missing.vectors;
            self.vectors.vector_predicates |= missing.vector_predicates;
        }
    }

    fn region(&self, region: usize) -> &Region {
        &self.compiled[region].as_ref().expect("live region").region
    }

    /// Function of the vCPU for a packet that stopped its region.
    fn service(&self, at: Position) -> Option<Service> {
        self.compiled[at.region]
            .as_ref()
            .expect("live region")
            .services[at.packet]
    }

    fn has_vectors(&self, region: usize) -> bool {
        self.compiled[region]
            .as_ref()
            .is_some_and(|compiled| compiled.vector)
    }

    /// Run a region and those that it links to on the frame, and note which
    /// registers they can change. Returns the region of the exit as well.
    fn run(&mut self, at: Position, budget: u32) -> Option<(usize, u32, RegionExit)> {
        let region = &self.compiled[at.region]
            .as_ref()
            .expect("live region")
            .region;
        let stopped = region.enter(&mut self.space.frame, at.packet, budget)?;
        let (changed, linked) = (region.changed(), self.space.linked);
        // Unchanged scalar registers have their value in the frame as well.
        self.changed.controls |= changed.controls | linked.controls;
        self.changed.predicates |= changed.predicates | linked.predicates;
        self.changed.guest |= changed.guest | linked.guest;
        self.changed.supervisor |= changed.supervisor | linked.supervisor;
        let vectors = self.space.frame.take_changed_vectors();
        self.changed.vectors |= vectors.vectors;
        self.changed.vector_predicates |= vectors.vector_predicates;
        let last = usize::from(stopped.identity);
        let (retired, exit) = (self.region(last)).result(&self.space.frame, stopped, budget);
        Some((last, retired, exit))
    }

    /// Copy the results back to the vCPU.
    fn publish(&mut self, registers: &mut HexagonRegisters) {
        if self.loaded {
            let changed = self.changed;
            self.space.frame.store(registers, changed);
            if changed.vectors != 0 || changed.vector_predicates != 0 {
                self.space.frame.store_vectors(registers, changed);
            }
            self.changed = Registers::default();
            self.system = Registers::default();
            self.loaded = false;
        }
    }
}

impl Drop for Regions {
    fn drop(&mut self) {
        self.clear();
        self.clear_spaces();
    }
}

impl HexagonVcpu {
    /// Memory may have changed since the last call of `run`.
    pub(crate) fn begin_regions(&mut self) {
        if let Some(mut regions) = self.jit.regions.take() {
            regions.start_slice(self);
            self.jit.regions = Some(regions);
        }
    }

    /// Let `step_regions` stop in front of the packets in `ranges` and of the
    /// one at `until`, unless it starts there. Other `ranges` than in the last
    /// call drop all regions, another `until` only those that contain it.
    pub(crate) fn stop_regions_at(&mut self, ranges: &Arc<StopRanges>, until: Option<u32>) {
        let has_new_ranges = self.jit.lasting_stops.ranges() != &**ranges;
        if has_new_ranges {
            self.jit.lasting_stops.set(ranges);
        }
        let stops = self.jit.lasting_stops.with(until.map(u64::from));
        if self.jit.stops == stops {
            return;
        }
        self.jit.stops = stops;
        let Some(regions) = &mut self.jit.regions else {
            return;
        };
        if has_new_ranges {
            regions.clear();
        } else if let Some(pc) = until {
            regions.remove_packet(pc);
        }
    }

    /// Execute up to `limit` packets. Returns the number of steps, where a
    /// packet with an exception counts as one, and the reason to stop.
    pub(crate) fn step_regions(&mut self, limit: u64) -> Result<(u64, Option<VcpuExit>)> {
        if !self.jit.enabled {
            return Ok((1, self.step_hot()?));
        }
        if self.shares_core() {
            return self.step_turn(limit);
        }
        if !self.regions_allowed() {
            return self.step_alone();
        }
        let mut regions = self.take_regions();
        let result = self.run_regions(&mut regions, limit, u32::MAX);
        self.jit.regions = Some(regions);
        result
    }

    fn take_regions(&mut self) -> Box<Regions> {
        match self.jit.regions.take() {
            Some(regions) => {
                debug_assert!(!regions.loaded);
                regions
            }
            None => Box::new(Regions::new(self)),
        }
    }

    /// Execute one packet on the vCPU while regions are not allowed.
    fn step_alone(&mut self) -> Result<(u64, Option<VcpuExit>)> {
        if let Some(regions) = &mut self.jit.regions {
            regions.forget_vectors();
        }
        Ok((1, self.step_hot()?))
    }

    /// Execute up to `limit` packets, and `callouts` of them on the vCPU.
    fn run_regions(
        &mut self,
        regions: &mut Regions,
        limit: u64,
        mut callouts: u32,
    ) -> Result<(u64, Option<VcpuExit>)> {
        let mut steps = 0;
        let mut resume = None;
        while steps < limit && callouts != 0 {
            let is_stop = steps != 0 && self.jit.stops.contains(self.regs.pc().into());
            if is_stop || !self.regions_allowed() {
                break;
            }
            regions.refresh(self);
            let mut event_due = self.event_due();
            let start = match std::mem::take(&mut resume) {
                _ if event_due => Start::Cold,
                Some(position) => Start::Region(position),
                None => self.locate(regions, self.regs.pc()),
            };
            let mut at = None;
            let mut service = None;
            let mut fault = None;
            match start {
                Start::Region(start) => {
                    let stop = self.run_compiled(regions, start, limit, &mut steps);
                    self.publish_region(regions);
                    let (stopped, is_fetched) = match stop {
                        Stop::Again => continue,
                        _ if steps >= limit => continue,
                        Stop::Packet(stopped) => (stopped, true),
                        Stop::Access(stopped, miss) => {
                            let words = regions.region(stopped.region).words(stopped.packet);
                            fault = self.refusal(miss, words);
                            (stopped, true)
                        }
                        Stop::Fault(stopped, error) => {
                            fault = Some(Err(error));
                            (stopped, true)
                        }
                        Stop::Fetch(stopped) => (stopped, false),
                    };
                    at = Some(stopped);
                    if is_fetched {
                        service = regions.service(stopped);
                    }
                    event_due = self.event_due();
                }
                Start::Packet(known) => service = known,
                Start::Cold => {}
            }
            steps += 1;
            self.jit.stats.region_callouts += u64::from(at.is_some());
            let attempted = self.regs.pc();
            let short = if event_due {
                None
            } else if let Some(outcome) = fault.filter(|fault| self.handles(fault)) {
                Some(self.raise(outcome))
            } else {
                service
                    .filter(|_| !self.jit.verify)
                    .map(|service| self.execute_service(service))
            };
            let exit = if let Some(result) = short {
                self.jit.attempted = attempted;
                self.jit.stats.short_callouts += 1;
                result?
            } else {
                let vector = at.is_none_or(|at| regions.region(at.region).vector(at.packet));
                callouts -= 1;
                // A packet without a region can already have code of its own.
                let exit = self.step_hot()?;
                if vector {
                    regions.forget_vectors();
                }
                exit
            };
            if exit.is_some() {
                return Ok((steps, exit));
            }
            resume = at.and_then(|at| {
                let packet = regions.region(at.region).index(self.regs.pc())?;
                Some(Position { packet, ..at })
            });
        }
        Ok((steps.max(1), None))
    }

    fn publish_region(&mut self, regions: &mut Regions) {
        self.keep_reservation(regions);
        let changed = regions.changed;
        if changed.guest != 0 || changed.supervisor != 0 {
            for register in changed.system() {
                // The region may have ended in front of its packet that writes
                // the register. An exception can leave a value in ELR that no
                // write has, so an old value must not be written again.
                let value = regions.space.frame.system(register);
                if value != self.system_register(register) {
                    self.set_system_register(register, value);
                }
            }
        }
        regions.publish(&mut self.regs);
        if changed.vectors != 0 || changed.vector_predicates != 0 {
            self.retire_region_vectors();
        }
    }

    /// Copy the registers into the frame that `region` uses. Regions that it
    /// links to need their guest and supervisor registers as well. Counters
    /// have to be copied before every run.
    fn stage(&self, regions: &mut Regions, region: usize) {
        regions.stage(&self.regs, region);
        let used = regions.region(region).used();
        let linked = regions.space.linked_uses;
        let missing = Registers {
            guest: (used.guest | linked.guest) & !regions.system.guest,
            supervisor: (used.supervisor | linked.supervisor) & !regions.system.supervisor,
            counters: used.counters | linked.counters,
            ..Registers::default()
        };
        if missing == Registers::default() {
            return;
        }
        let (guest, supervisor, services) = match (self.hardware(), &self.hvm) {
            (Some(hw), _) => (hw.check_guest_register(0).is_ok(), hw.monitor(), false),
            (None, Some(vm)) => {
                let guest = vm.check_guest_register(0).is_ok();
                // PKTCOUNT does not count these packets, and regions count
                // all of theirs.
                let counts = self.regs.usr() & PCGME != 0;
                (guest, false, guest && !counts)
            }
            (None, None) => (false, false, false),
        };
        let frame = &mut regions.space.frame;
        frame.permit_system(guest, supervisor, services);
        frame.set_interrupt_ready(self.interrupt_ready());
        for register in missing.system() {
            let value = self.system_register(register);
            regions.space.frame.set_system(register, value);
        }
        for counter in missing.counters() {
            let frame = &mut regions.space.frame;
            if counter == Counter::Timer {
                frame.set_timer(self.region_timer());
            } else {
                let (value, step) = self.region_counter(counter);
                frame.set_counter(counter, value, step);
            }
        }
        regions.system.guest |= missing.guest;
        // A timer can raise its line at the end of the run.
        regions.system.supervisor |= missing.supervisor & !IPENDAD;
    }

    /// Value of a guest or supervisor register, or zero in a profile without
    /// it. No packet reads that value.
    fn system_register(&self, register: SystemRegister) -> u32 {
        match (register, self.hardware(), &self.hvm) {
            (SystemRegister::Guest(index), Some(hw), _) => hw.read_guest(index),
            (SystemRegister::Guest(index), None, Some(vm)) => vm.events.record[usize::from(index)],
            (SystemRegister::Enable, _, Some(vm)) => vm.interrupts_enabled().into(),
            (SystemRegister::Supervisor(index), Some(hw), _) => hw.read(index),
            _ => 0,
        }
    }

    fn interrupt_ready(&self) -> bool {
        self.hvm.as_ref().is_some_and(|vm| vm.interrupt_ready())
    }

    /// Exchange the interrupt state with the frame after native code ran and
    /// its packets retired. The timer may have raised its line.
    fn exchange_interrupts(&mut self, regions: &mut Regions) {
        if !regions.system.interrupt_enable() {
            return;
        }
        if regions.changed.interrupt_enable() {
            let enable = regions.space.frame.system(SystemRegister::Enable);
            self.set_system_register(SystemRegister::Enable, enable);
        }
        let ready = self.interrupt_ready();
        regions.space.frame.set_interrupt_ready(ready);
    }

    fn set_system_register(&mut self, register: SystemRegister, value: u32) {
        match (register, self.hardware.as_deref_mut(), &mut self.hvm) {
            (SystemRegister::Guest(index), Some(hw), _) => hw.write_guest(index, value),
            (SystemRegister::Guest(index), None, Some(vm)) => {
                vm.events.record[usize::from(index)] = value;
            }
            (SystemRegister::Enable, _, Some(vm)) => vm.enable_interrupts(value != 0),
            (SystemRegister::Supervisor(index), Some(hw), _) => hw.write(index, value),
            _ => {}
        }
    }

    /// Find or compile the region for an address.
    fn locate(&mut self, regions: &mut Regions, pc: u32) -> Start {
        if let Some(position) = regions.position(pc) {
            return Start::Region(position);
        }
        // The vCPU reports the exception of a fetch.
        let Some(page) = self.code_page(pc & !(PAGE - 1), regions) else {
            return Start::Cold;
        };
        let place = (pc, page);
        let known = match regions.slots.entry(place).or_insert(Slot::Cold(0)) {
            Slot::Cold(count) if *count + 1 < self.jit.region_threshold => {
                *count += 1;
                return Start::Cold;
            }
            Slot::Cold(_) => None,
            Slot::Rejected { words, service } => Some((*words, *service)),
            Slot::Compiled(at) => return Start::Region(*at),
        };
        let Some(words) = self.packet_at(pc) else {
            return Start::Cold;
        };
        // Nobody counts the stores to a page without compiled code.
        if let Some((known, service)) = known
            && known == words
        {
            return Start::Packet(service);
        }
        if regions.compiled.len() >= CAPACITY {
            regions.clear();
        }
        match self.compile_region(regions, pc, None) {
            Some(compiled) => {
                self.jit.stats.regions += 1;
                Start::Region(regions.insert(self, compiled))
            }
            None => {
                let service = Service::of_packet(&words, self._isa);
                let rejected = Slot::Rejected { words, service };
                regions.slots.insert(place, rejected);
                Start::Packet(service)
            }
        }
    }

    /// Find or compile the tail with a packet whose block is longer than the
    /// budget. None if the vCPU has to execute the packet.
    fn locate_tail(&mut self, regions: &mut Regions, at: Position) -> Option<Position> {
        let compiled = regions.compiled[at.region].as_ref()?;
        let place = |index: usize| {
            let pc = compiled.region.pc(index);
            (pc, compiled.host(pc))
        };
        // Without a budget, not even one packet of a tail can run.
        if compiled.tail {
            return None;
        }
        if let Some(&Slot::Compiled(tail)) = regions.tails.get(&place(at.packet)) {
            return Some(tail);
        }
        let block = compiled.region.block(at.packet);
        if block.len() == 1 {
            return None;
        }
        let start = place(block.start);
        let Slot::Cold(count) = regions.tails.entry(start).or_insert(Slot::Cold(0)) else {
            return None;
        };
        *count += 1;
        if *count < HOT_TAIL || regions.compiled.len() >= CAPACITY {
            return None;
        }
        *count = 0;
        // The budget never covers the last packet.
        let tail = self.compile_region(regions, start.0, Some(block.len() - 1))?;
        self.jit.stats.tails += 1;
        let first = regions.insert(self, tail);
        let index = regions.region(first.region).index(self.regs.pc())?;
        Some(Position {
            packet: index,
            ..first
        })
    }

    /// Run regions from `start` until a packet needs the vCPU, or other threads
    /// need its attention. The caller publishes the registers.
    fn run_compiled(
        &mut self,
        regions: &mut Regions,
        start: Position,
        limit: u64,
        steps: &mut u64,
    ) -> Stop {
        // Threads of a core have no pointers for stores to shared memory.
        if !regions.shared || self.shares_core() {
            return self.run_native(regions, start, limit, steps);
        }
        struct Section<'a>(&'a mut HexagonVcpu);
        impl Drop for Section<'_> {
            fn drop(&mut self) {
                self.0.monitor.end_direct_stores();
            }
        }
        let revoked = self.monitor.begin_direct_stores();
        let section = Section(self);
        if revoked {
            regions.stop_stores();
            // The other CPU can have changed code or a page table since the
            // last refresh.
            return Stop::Again;
        }
        section.0.run_native(regions, start, limit, steps)
    }

    fn run_native(
        &mut self,
        regions: &mut Regions,
        start: Position,
        limit: u64,
        steps: &mut u64,
    ) -> Stop {
        let first = *steps;
        let mut at = start;
        let mut misses = 0;
        // The last region ended at an address without a link.
        let mut left = false;
        loop {
            match self.check_region(regions, at.region) {
                Check::Current => {}
                Check::Absent => return Stop::Fetch(at),
                Check::Changed => return Stop::Again,
            }
            if regions.region(at.region).callout(at.packet)
                || regions.has_vectors(at.region) && !self.vectors_enabled()
            {
                return Stop::Packet(at);
            }
            // Another CPU could store between the two executions of a packet.
            if self.jit.verify && !regions.shared {
                self.publish_region(regions);
                return self.verify_packet(regions, at, steps);
            }
            self.stage(regions, at.region);
            if std::mem::take(&mut left) {
                self.jit.stats.region_links += u64::from(regions.link(at));
            }
            if regions.shared && self.monitor.take_revocation() {
                regions.stop_stores();
                return Stop::Again;
            }
            let budget = (limit - *steps)
                .min(QUANTUM)
                .min(self.packets_until_event());
            let Some((last, retired, exit)) = regions.run(at, budget as u32) else {
                // Fewer packets than the next block are left.
                match self.locate_tail(regions, at) {
                    Some(tail) => {
                        // It does not test its stores against a reservation
                        // that another region left.
                        self.keep_reservation(regions);
                        at = tail;
                    }
                    None => return Stop::Packet(at),
                }
                continue;
            };
            self.jit.stats.region_entries += 1;
            self.retire_native(retired.into());
            self.exchange_interrupts(regions);
            *steps += u64::from(retired);
            if retired != 0 {
                misses = 0;
            }
            let pc = match exit {
                RegionExit::Packet { index, miss } => {
                    at = Position {
                        region: last,
                        packet: index,
                    };
                    self.regs.set_pc(regions.region(last).pc(index));
                    misses += 1;
                    if misses <= MISSES
                        && let Some(miss) = miss
                        && self.install(regions, miss).is_some()
                    {
                        continue;
                    }
                    let alone = miss.and_then(|miss| self.run_alone(regions, at, miss));
                    match alone {
                        Some(Alone::Retired(changed)) => {
                            *steps += 1;
                            if changed {
                                return Stop::Again;
                            }
                        }
                        Some(Alone::Refused(error)) => return Stop::Fault(at, error),
                        Some(Alone::Missed(miss)) => return Stop::Access(at, miss),
                        None => return Stop::Packet(at),
                    }
                    self.regs.pc()
                }
                RegionExit::Leave { pc } => {
                    left = true;
                    pc
                }
                RegionExit::Budget { pc } => pc,
            };
            // Another region would not test its stores against it.
            self.keep_reservation(regions);
            self.regs.set_pc(pc);
            // The next region gets a whole quantum again, so a short rest does
            // not force its first packets onto the vCPU.
            let ended = *steps >= limit || *steps - first >= QUANTUM / 2;
            if ended || self.event_due() {
                return Stop::Again;
            }
            match regions.position(pc) {
                Some(next) => at = next,
                None => return Stop::Again,
            }
        }
    }

    pub(super) fn retire_native(&mut self, count: u64) {
        self.retire_region_packets(count);
        self.jit.stats.native_packets = self.jit.stats.native_packets.wrapping_add(count);
        self.jit.stats.region_packets = self.jit.stats.region_packets.wrapping_add(count);
    }
}

impl Cache {
    pub(super) fn clear_regions(&mut self) {
        if let Some(regions) = &mut self.regions {
            regions.clear();
        }
    }
}
