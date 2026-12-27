//! Random programs of many packets with loops, branches, calls and faults, in
//! regions of several shapes and in the interpreter. The encoding tests only
//! compare single packets.
use super::runs::{Engine, Machine, Mode, Program};
use super::samples::{self, Sample};
use super::*;
use crate::clocks::PACKET_CYCLES;
use crate::decode::{ThreadCommand, TlbCommand};
use crate::hvm::{Hvm, events::Resume, mmu::AddressSpace};
use crate::{HexagonCore, HexagonHardware};
use rax_devices_hexagon::comet_timer;
use rax_smir::lower::cross::hexagon::region::{Options, Region};
use rax_smir::optimize::OptLevel;
use std::ops::Range;

/// Registers with aligned addresses and with small multiples of eight. The
/// packets of a program do not write them, except for increments.
pub(super) const BASES: Range<usize> = 16..24;
const INDICES: Range<usize> = 24..28;
/// Return address, which only calls change.
pub(super) const LINK: usize = 31;
const STREAM_RAM: usize = 0x4_0000;
/// Page tables of the virtual machines.
const ROOT: u32 = 0x8000;
const PAGES: u32 = ROOT + 0x1000;
/// Event vectors of the Monitor, behind the code.
const EVENTS: u32 = 0x1800;
/// Page behind the event vectors, and another page with similar code.
/// Unusual programs cross into the first one, and sometimes it is translated
/// to the second one.
const NEXT_CODE: u32 = 0x2000;
const OTHER_CODE: u32 = 0x3000;

/// Prefixes of the names of all memory accesses.
const ACCESSES: [&str; 14] = [
    "L2_",
    "L4_",
    "L6_",
    "S2_store",
    "S4_store",
    "S2_pstore",
    "S4_pstore",
    "SL1_",
    "SS1_",
    "SS2_",
    "Y2_dc",
    "V6_vL32",
    "V6_vS32",
    "V6_zL",
];

pub(super) struct Pools {
    scalar: Vec<Sample>,
    vector: Vec<Sample>,
    branches: Vec<Sample>,
    /// Gathers and scatters.
    pub(super) indexed: Vec<Sample>,
}

impl Pools {
    fn new(version: u16) -> Self {
        let mut scalar = samples::scalar();
        let mut vector = samples::hvx();
        scalar.retain(|sample| sample.since() <= version);
        vector.retain(|sample| sample.since() <= version);
        // Everything with a displacement, and the loop setup.
        let branches = samples::scalar()
            .into_iter()
            .filter(|sample| {
                let name = sample.name();
                let direct = name.starts_with("J4_") && !name.starts_with("J4_hint");
                let jump = name.starts_with("J2_")
                    && !name.starts_with("J2_trap")
                    && !name.starts_with("J2_jumpr")
                    && !name.starts_with("J2_callr")
                    && name != "J2_pause";
                sample.since() <= version && (direct || jump)
            })
            .collect();
        let mut indexed = samples::hvx();
        indexed.retain(|sample| {
            let name = sample.name();
            let known = name.starts_with("V6_vgather") || name.starts_with("V6_vscatter");
            known && sample.since() <= version
        });
        Self {
            scalar,
            vector,
            branches,
            indexed,
        }
    }

    /// Accesses at a register, most of which stay in the page of the last one,
    /// and some arithmetic beside them.
    fn of_accesses(version: u16) -> Self {
        let mut pools = Self::new(version);
        let is_near = |name: &str| {
            let near = ["_io", "_pi", "_ai"]
                .iter()
                .any(|form| name.ends_with(form));
            near && ACCESSES.iter().any(|prefix| name.starts_with(prefix))
        };
        pools
            .scalar
            .retain(|sample| is_near(sample.name()) || sample.name().starts_with("A2_add"));
        pools
            .vector
            .retain(|sample| is_near(sample.name()) || sample.name().starts_with("V6_vadd"));
        pools
    }

    fn pick<'a>(&'a self, random: &mut Random) -> &'a Sample {
        let vector = !self.vector.is_empty() && random.below(3) == 0;
        let pool = if vector { &self.vector } else { &self.scalar };
        &pool[random.below(pool.len() as u64) as usize]
    }
}

/// Give an access a base register that holds an address.
fn confine(sample: &Sample, words: &mut [u32], random: &mut Random) {
    let name = sample.name();
    if !ACCESSES.iter().any(|prefix| name.starts_with(prefix)) {
        return;
    }
    let vector = name.starts_with("V6_");
    let indexed = name.contains("_rr") || name.contains("_ur");
    let word = words.last_mut().expect("packet has a word");
    for field in samples::fields(sample, *word) {
        let range = match field.letter {
            b'x' => BASES,
            b's' if !vector => BASES,
            b't' if vector => BASES,
            b't' if indexed && name.starts_with("L4_") => INDICES,
            b'u' if indexed => INDICES,
            _ => continue,
        };
        let register = range.start as u32 + random.below(range.len() as u64) as u32;
        let value = match field.bits.len() {
            5 => register,
            // R0 to R7 and R16 to R23.
            4 => register - 8,
            _ => continue,
        };
        *word = samples::scatter(*word, field.bits, value);
    }
}

/// Put random instructions of one word in front of the last ones.
pub(super) fn group(pools: &Pools, last: Vec<u32>, random: &mut Random) -> Vec<u32> {
    let mut words = Vec::new();
    for _ in last.len()..1 + random.below(4) as usize {
        let sample = pools.pick(random);
        let mut varied = samples::vary(sample, random);
        confine(sample, &mut varied, random);
        match varied[..] {
            [word] if word & 0xc000 != 0 => words.push(word & !0xc000 | 0x4000),
            _ => break,
        }
    }
    words.extend(last);
    words
}

pub(super) struct Packet {
    pub(super) words: Vec<u32>,
    /// Bits of a displacement in the last word.
    pub(super) displacement: Option<&'static [u8]>,
    /// The packet can continue at any address and change the return address.
    pub(super) indirect: bool,
    /// The packet computes the address of another packet with one word.
    pub(super) names_packet: bool,
}

impl Packet {
    pub(super) fn new(words: Vec<u32>) -> Self {
        Self {
            words,
            displacement: None,
            indirect: false,
            names_packet: false,
        }
    }
}

/// The interpreter as a filter for packets that complete.
struct Filter {
    cpu: HexagonVcpu,
}

impl Filter {
    fn new(isa: HexagonIsa) -> Self {
        let ram =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), STREAM_RAM)]).unwrap());
        let cpu = cpu(&ram, isa, &HexagonRegisters::default());
        Self { cpu }
    }

    /// Whether a packet completes with several register values and leaves
    /// the reserved registers as they are.
    fn accepts(&mut self, packet: &Packet, unusual: bool, random: &mut Random) -> bool {
        let next = CODE + 4 * packet.words.len() as u32;
        load(&self.cpu.mem, CODE, &packet.words);
        (0..3).all(|_| {
            let mut regs = registers(random, false);
            seed_registers(&mut regs, random, &[CODE]);
            if unusual {
                seed_unusual(&mut regs, random, &[CODE]);
            }
            regs.c[1] = 0;
            regs.c[3] = 0;
            self.cpu.regs = regs.clone();
            if !matches!(self.cpu.step_insn(), Ok(None)) {
                return false;
            }
            let after = &self.cpu.regs;
            let near = BASES.clone().all(|r| {
                let change = after.r[r].wrapping_sub(regs.r[r]) as i32;
                change.unsigned_abs() < 0x400
            });
            let same =
                INDICES.clone().all(|r| after.r[r] == regs.r[r]) && after.c[11] == regs.c[11];
            let jumps = packet.displacement.is_some() || packet.indirect;
            let falls = jumps || after.pc() == next;
            let link = jumps || after.r[LINK] == regs.r[LINK];
            near && same && falls && link
        })
    }
}

/// Values that the accesses and branches of a program can use.
fn seed_registers(regs: &mut HexagonRegisters, random: &mut Random, starts: &[u32]) {
    for r in BASES {
        regs.r[r] = DATA + 0x1000 + random.below(0x2000) as u32 * 8;
    }
    for r in INDICES {
        regs.r[r] = random.below(64) as u32 * 8;
    }
    let mut start = || starts[random.below(starts.len() as u64) as usize];
    regs.r[LINK] = start();
    regs.c[0] = start();
    regs.c[2] = start();
    regs.r[29] = DATA + 0x8000;
    regs.r[30] = DATA + 0x9000;
    regs.c[11] = DATA + 0x4000;
}

/// Values for the packets of [`unusual`]: addresses of packets that sometimes
/// are not aligned, limits of gathers and scatters, and offsets.
fn seed_unusual(regs: &mut HexagonRegisters, random: &mut Random, starts: &[u32]) {
    let mut target = || {
        let start = starts[random.below(starts.len() as u64) as usize];
        match random.below(12) {
            0 => start + 1 + random.below(7) as u32,
            _ => start,
        }
    };
    regs.r[unusual::TARGET] = target();
    regs.r[LINK] = target();
    regs.c[0] = target();
    regs.c[2] = target();
    for modifier in [6, 7] {
        if random.below(2) == 0 {
            regs.c[modifier] = [0x7f, 0x7fc, 0xfff, 0x1_ffff][random.below(4) as usize];
        }
    }
    for vector in &mut regs.v {
        let limit = [0x100, 0x1000, 0x2000][random.below(3) as usize];
        let aligned = [!0, !0x1_0001, !0x3_0003][random.below(3) as usize];
        if random.below(2) == 0 {
            for word in vector {
                let halves = (random.below(limit) << 16 | random.below(limit)) as u32;
                *word = halves & aligned;
            }
        }
    }
    if random.below(2) == 0 {
        regs.q.as_flattened_mut().fill(u32::MAX);
    }
}

/// A transfer between general registers and any guest or supervisor register.
/// Writes leave the registers alone that select the address space and the
/// interrupts.
fn system_transfer(random: &mut Random) -> u32 {
    const WRITTEN: [u32; 7] = [0, 1, 3, 4, 5, 11, 28];
    let general = random.below(16) as u32;
    let guests = if random.below(3) == 0 { 32 } else { 4 };
    let guest = random.below(guests) as u32;
    let supervisor = random.below(32) as u32;
    let written = WRITTEN[random.below(7) as usize];
    let pair = random.below(2) as u32;
    let even = |register: u32| register & !pair;
    let word = match random.below(6) {
        0 => 0x6a20_0000 - (pair << 25) | even(guest) << 16 | even(general),
        1 => 0x6200_0000 + (pair << 24) | even(general) << 16 | even(guest),
        2 => 0x6e80_0000 + (pair * 0x0080_0000) | even(supervisor) << 16 | even(general),
        3 if pair != 0 => 0x6d00_0000 | even(general) << 16 | written & 4,
        3 => 0x6700_0000 | general << 16 | written,
        4 => 0x6500_0000 | pair << 21 | general << 16,
        _ => 0x6d80_0000 | (general & !1) << 16,
    };
    word | 0xc000
}

/// Words of a program and the addresses of its packets.
struct Stream {
    words: Vec<u32>,
    starts: Vec<u32>,
    /// The program contains packets of [`unusual`].
    unusual: bool,
}

impl Stream {
    fn new(
        pools: &Pools,
        filter: &mut Filter,
        guest: Guest,
        unusual: bool,
        random: &mut Random,
    ) -> Self {
        let count = 4 + random.below(28) as usize;
        let mut packets = Vec::new();
        while packets.len() < count {
            if unusual && random.below(4) == 0 {
                let (rare, filtered) = unusual::packets(pools, guest, random);
                if !filtered || rare.iter().all(|it| filter.accepts(it, unusual, random)) {
                    packets.extend(rare);
                }
                continue;
            }
            if guest != Guest::User && random.below(8) == 0 {
                packets.push(Packet::new(vec![system_transfer(random)]));
                continue;
            }
            if random.below(24) == 0 {
                packets.push(Packet::new(vec![0x529f_c000])); // jumpr R31
                continue;
            }
            let branch = random.below(4) == 0;
            let packet = if branch {
                let index = random.below(pools.branches.len() as u64) as usize;
                let sample = &pools.branches[index];
                let last = samples::vary(sample, random);
                let fields = samples::fields(sample, last[last.len() - 1]);
                let mut fields = fields.iter();
                let displacement = fields.find(|field| field.letter == b'i').unwrap().bits;
                let mut words = group(pools, last, random);
                // The filter has no other packet that could be the target.
                let last = words.last_mut().unwrap();
                *last = samples::scatter(*last, displacement, 0);
                Packet {
                    displacement: Some(displacement),
                    ..Packet::new(words)
                }
            } else {
                let sample = pools.pick(random);
                let mut last = samples::vary(sample, random);
                confine(sample, &mut last, random);
                let mut words = group(pools, last, random);
                // Ends of loop 0, loop 1 and both loops.
                match (random.below(4), words.len()) {
                    (0, 2..) => words[0] = words[0] & !0xc000 | 0x8000,
                    (1, 3..) => words[1] = words[1] & !0xc000 | 0x8000,
                    (2, 3..) => {
                        for word in &mut words[..2] {
                            *word = *word & !0xc000 | 0x8000;
                        }
                    }
                    _ => {}
                }
                Packet::new(words)
            };
            if filter.accepts(&packet, unusual, random) {
                packets.push(packet);
            }
        }
        let count = packets.len();
        // { jump start }
        let displacement = samples::scalar()
            .iter()
            .find(|sample| sample.name() == "J2_jump")
            .map(|sample| samples::fields(sample, sample.words[0])[0].bits);
        packets.push(Packet {
            displacement,
            ..Packet::new(vec![0x5800_c000])
        });
        // Unusual programs end on the next page.
        let origin = if unusual {
            NEXT_CODE - 4 * random.below(100) as u32
        } else {
            CODE
        };
        let mut starts = vec![origin];
        for packet in &packets {
            starts.push(starts[starts.len() - 1] + 4 * packet.words.len() as u32);
        }
        // Copies replace packets of one word, but no branches.
        let single = |packet: &Packet| packet.words.len() == 1 && packet.displacement.is_none();
        let places = packets.iter().zip(&starts);
        let single: Vec<u32> = places
            .filter(|(packet, _)| single(packet))
            .map(|(_, &start)| start)
            .collect();
        let mut words = Vec::new();
        for (index, mut packet) in packets.into_iter().enumerate() {
            if packet.names_packet {
                let other = single[random.below(single.len() as u64) as usize];
                let offset = other.wrapping_sub(starts[index]);
                packet.words = unusual::address(offset).into();
            }
            if let Some(bits) = packet.displacement {
                let target = if index == count {
                    0
                } else {
                    // Near packets, more often behind the branch.
                    let target = index as i64 + random.below(9) as i64 - 3;
                    target.clamp(0, count as i64) as usize
                };
                let words = starts[target].wrapping_sub(starts[index]) as i32 / 4;
                let last = packet.words.last_mut().unwrap();
                *last = samples::scatter(*last, bits, words as u32);
            }
            words.extend(packet.words);
        }
        starts.pop();
        Self {
            words,
            starts,
            unusual,
        }
    }

    /// Continue behind a packet that cannot complete.
    fn skip(&self, pc: u32) -> u32 {
        let origin = self.starts[0];
        let next = self.starts.iter().find(|&&start| start > pc);
        next.copied().filter(|_| pc >= origin).unwrap_or(origin)
    }

    /// What a failure prints.
    fn name(&self) -> String {
        format!("code at {:#x} {:08x?}", self.starts[0], self.words)
    }

    /// Load the code, and a similar one for another page.
    fn load(&self, ram: &GuestMemoryMmap, endian: Endianness) {
        load_as(ram, self.starts[0], &self.words, endian);
        let ends = self.starts[1..].iter();
        for (index, (&start, &end)) in self.starts.iter().zip(ends).enumerate() {
            if start < NEXT_CODE || end > OTHER_CODE {
                continue;
            }
            let first = (start - self.starts[0]) as usize / 4;
            let words = &self.words[first..][..(end - start) as usize / 4];
            // Some packets only consist of { nop }.
            let other = words.iter().map(|word| match word & 0xc000 {
                _ if index % 3 != 0 => *word,
                0 => 0x7f00_c000,
                parse => 0x7f00_0000 | parse,
            });
            let other: Vec<u32> = other.collect();
            load_as(ram, start - NEXT_CODE + OTHER_CODE, &other, endian);
        }
    }
}

/// Entries for all pages of RAM. Pages with data can have fewer permissions
/// or another address.
fn page_table(unusual: bool, random: &mut Random) -> Vec<u32> {
    let data = DATA >> 12..STREAM_RAM as u32 >> 12;
    let pages = 0..data.end;
    let next_code = match random.below(8) {
        _ if !unusual => NEXT_CODE | 0xe20,
        0 => 0,
        1 => NEXT_CODE | 0x620, // not executable
        2..=4 => OTHER_CODE | 0xe20,
        _ => NEXT_CODE | 0xe20,
    };
    let entries = pages.map(|page| {
        let other = data.start + random.below(data.len() as u64) as u32;
        let permissions = match random.below(10) {
            _ if page == NEXT_CODE >> 12 && next_code == 0 => return 0,
            _ if page == NEXT_CODE >> 12 => return next_code | 7 << 6,
            _ if !data.contains(&page) => 0xe20,
            0 => 0x220, // user, read
            1 => 0x420, // user, write
            2 => 0x600, // read and write in guest mode
            3 => return 0,
            4 | 5 => return other << 12 | 0x620 | 7 << 6,
            // A device memory type, which only scalar accesses can use.
            6 => return page << 12 | 0x620 | 4 << 6,
            _ => 0x620,
        };
        page << 12 | permissions | 7 << 6
    });
    entries.collect()
}

/// Entries for the last pages of the address space, which map the pages with
/// data.
fn last_pages(random: &mut Random) -> [u32; 32] {
    std::array::from_fn(|_| {
        let page = DATA + (random.below(32) << 12) as u32;
        [page | 0x7e0, page | 0x7e0, page | 0x3e0, 0][random.below(4) as usize]
    })
}

/// The same for the translation buffer of a Monitor, with a few entries that
/// overlap others or belong to another address space.
fn translations(unusual: bool, random: &mut Random) -> Vec<u64> {
    const GLOBAL: u64 = 1 << 62;
    let data = u64::from(DATA >> 12);
    let mut pages: Vec<(u32, u64)> = page_table(unusual, random).into_iter().zip(0..).collect();
    if unusual {
        for (_, page) in &mut pages[..data as usize] {
            *page |= GLOBAL >> 32;
        }
        let last = GLOBAL >> 32 | 0xf_ffe0;
        pages.extend(last_pages(random).into_iter().zip(last..));
        // Address space 1 has other pages with data.
        let other = page_table(unusual, random).into_iter().zip(1 << 20..);
        pages.extend(other.skip(data as usize));
    }
    let mut entries: Vec<u64> = pages
        .into_iter()
        .map(|(entry, page)| {
            let entry = u64::from(entry);
            let physical = entry >> 12;
            let cache = entry >> 6 & 7;
            // Bits 11 to 9 are X, W and R, and bit 5 is U.
            let [x, w, r, u] = [11, 10, 9, 5].map(|bit| entry >> bit & 1);
            let valid = u64::from(entry != 0);
            let permissions = x << 31 | w << 30 | r << 29 | u << 28;
            valid << 63 | page << 32 | permissions | cache << 24 | physical << 1 | 1
        })
        .collect();
    for _ in 0..random.below(3) {
        let page = data + random.below(32);
        let space = random.below(2);
        // 16 KiB with all permissions.
        let physical = (page & !3) << 1 | 2;
        entries.push(1 << 63 | space << 52 | page << 32 | 0xf7 << 24 | physical);
    }
    entries
}

/// Give a virtual processor event vectors, and a timer interrupt behind the
/// given number of packets.
fn interrupt_after(vm: &mut Hvm, packets: u64) {
    vm.user = false;
    // vmsetvec, vmintop(locen, IRQ) and vmsetie.
    for (number, arguments) in [
        (2, [EVENTS, 0]),
        (5, [3, comet_timer::IRQ.into()]),
        (3, [1, 0]),
    ] {
        let mut r = [0; 32];
        r[..2].copy_from_slice(&arguments);
        let done = vm.service(0, number, &mut r, |_, _| false);
        assert!(matches!(done, Ok(Resume::Next)), "{done:?}");
    }
    let timer = &mut vm.time.timer;
    *timer = Default::default();
    timer.write(comet_timer::BASE, 1u32.to_le_bytes());
    timer.write(comet_timer::BASE + 8, 1u32.to_le_bytes());
    let deadline = timer.deadline().expect("enabled timer");
    let expired = timer.advance(deadline - packets * PACKET_CYCLES);
    assert!(!expired);
}

/// Write the translation buffer, EVB and SYSCFG.
pub(super) fn configure(hw: &mut HexagonHardware, entries: &[u64], config: u32) {
    for index in 0..128 {
        let entry = entries.get(index).copied().unwrap_or(0);
        let write = hw.request_tlb(TlbCommand::Write, index as u32, entry);
        hw.publish_tlb(write.change.expect("written entry"));
    }
    hw.write(16, EVENTS);
    hw.write(18, config);
}

/// SSR with XE, XA, CE, GM and UM, but without EX.
fn monitor_status(random: &mut Random) -> u32 {
    let mode = [0, 1, 1, 0b1001][random.below(4) as usize] << 16;
    let vectors = u32::from(random.below(8) != 0) << 31;
    let context = random.below(2) as u32;
    vectors | context << 27 | (random.below(2) as u32) << 23 | mode
}

/// The processor that runs a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Guest {
    User,
    Virtual,
    Monitor,
}

impl Guest {
    /// Change the address translation and the privilege.
    fn remap(self, machines: &mut [Machine], unusual: bool, random: &mut Random) {
        match self {
            Guest::User => {}
            Guest::Virtual => {
                let (table, user) = (page_table(unusual, random), random.below(2) == 0);
                let interrupt = (random.below(2) == 0).then(|| 1 + random.below(300));
                let space = if unusual && random.below(2) == 0 {
                    unusual::space(random.below(unusual::SPACES.into()) as u32)
                } else {
                    AddressSpace::Table(ROOT)
                };
                for machine in machines {
                    unusual::fill_space(&machine.ram, space, &table, machine.cpu.endian);
                    let vm = machine.cpu.hvm.as_mut().expect("virtual processor");
                    vm.map = space;
                    if let Some(packets) = interrupt {
                        interrupt_after(vm, packets);
                    }
                    vm.user = user;
                }
            }
            Guest::Monitor => {
                let entries = translations(unusual, random);
                let status = monitor_status(random);
                // SYSCFG with the MMU, and sometimes the instruction cache.
                let config = 1 | (random.below(2) as u32) << 1;
                for machine in machines {
                    let hw = machine.cpu.hardware.as_deref_mut().expect("Monitor");
                    configure(hw, &entries, config);
                    hw.write(6, status);
                }
            }
        }
    }

    /// Continue in another address space or mode, whose entries stay as they
    /// are.
    fn switch(self, machines: &mut [Machine], random: &mut Random) {
        let space = unusual::space(random.below(unusual::SPACES.into()) as u32);
        let status = monitor_status(random) | (random.below(2) as u32) << 8;
        let user = random.below(2) == 0;
        for machine in machines {
            if let Some(vm) = &mut machine.cpu.hvm {
                vm.map = space;
                vm.user = user;
            } else if let Some(hw) = machine.cpu.hardware.as_deref_mut() {
                hw.write(6, status);
                // SSR.XA can name another vector context.
                hw.select_vectors(hw.vector_index(), &mut machine.cpu.regs);
            }
        }
    }

    /// Whether the last slice ended with an exception. The next one starts
    /// behind the packet with it.
    fn resume(self, machine: &mut Machine, stream: &Stream, completed: bool) -> bool {
        let mut pc = machine.cpu.regs.pc();
        if let Some(hw) = machine.cpu.hardware.as_deref_mut() {
            if pc & !0xff != EVENTS {
                return false;
            }
            pc = hw.read(3);
            hw.write(6, hw.read(6) & !(1 << 17));
        } else if let Some(vm) = &mut machine.cpu.hvm {
            if pc & !0xff == EVENTS {
                let mut r = machine.cpu.regs.r;
                let Ok(Resume::Transfer(link)) = vm.service(0, 1, &mut r, |_, _| false) else {
                    panic!("return from an event");
                };
                machine.cpu.regs.r = r;
                pc = link;
            } else if completed && !vm.events.stopped {
                return false;
            }
            // An event without a vector stops the processor, whose attempts
            // then complete without a packet.
            vm.events.stopped = false;
        } else if completed {
            return false;
        }
        machine.cpu.regs.set_pc(stream.skip(pc));
        true
    }
}

/// Change a part of the registers.
fn reseed(
    regs: &HexagonRegisters,
    stream: &Stream,
    guest: Guest,
    random: &mut Random,
) -> HexagonRegisters {
    let mut regs = regs.clone();
    let fresh = registers(random, false);
    for r in 0..32 {
        if random.below(2) == 0 {
            regs.r[r] = fresh.r[r];
        }
        if random.below(4) == 0 {
            regs.v[r] = fresh.v[r];
        }
    }
    if random.below(2) == 0 {
        (regs.p, regs.q) = (fresh.p, fresh.q);
        regs.c[4] = fresh.c[4];
    }
    for c in [1, 3, 6, 7, 8, 12, 13, 17] {
        regs.c[c] = fresh.c[c];
    }
    // USR.{PCUME,PCGME,PCMME}, with which packets count.
    regs.c[8] |= (random.below(8) as u32) << 10;
    seed_registers(&mut regs, random, &stream.starts);
    if stream.unusual {
        seed_unusual(&mut regs, random, &stream.starts);
        if random.below(3) == 0 {
            // Traps at FP exceptions, whose sticky flags can be set already.
            regs.c[8] |= (random.below(32) as u32) << 25;
        }
        if random.below(3) == 0 {
            // The end of the address space, or the code.
            let base = BASES.start + random.below(BASES.len() as u64) as usize;
            let offset = 4 * random.below(64) as u32;
            regs.r[base] = match random.below(2) {
                0 => 0u32.wrapping_sub(offset),
                _ => stream.starts[0] + offset,
            };
        }
    }
    if random.below(3) == 0 {
        let base = BASES.start + random.below(BASES.len() as u64) as usize;
        let offset = 8 * random.below(20) as u32;
        regs.r[base] = match random.below(if guest == Guest::Virtual { 6 } else { 5 }) {
            // The last line of RAM, no alignment, or no RAM.
            0 => STREAM_RAM as u32 - 8 - offset,
            1 => regs.r[base] + 1,
            2 => 0x7000_0000,
            // The page with the code, and the code itself.
            3 => CODE + 0x800 + offset,
            4 => CODE + offset,
            // Entries of the pages with data.
            _ => PAGES + (DATA >> 12) * 4 + offset / 2,
        };
    }
    if random.below(2) == 0 {
        regs.set_pc(stream.starts[random.below(stream.starts.len() as u64) as usize]);
    }
    regs
}

fn has_dma(isa: HexagonIsa) -> bool {
    HexagonHardware::revision(isa) >= 0x68
}

/// Let the DMA engine of a processor copy data, or similar code over the last
/// page of an unusual program, while the program continues. The descriptors,
/// their data and their targets are pages that the program uses and that
/// sometimes have no translation.
fn start_transfer<'a>(machines: impl Iterator<Item = &'a mut Machine>, random: &mut Random) {
    /// Behind the event vectors.
    const COMMANDS_AT: u32 = 0x1c00;
    const COMMANDS: [u32; 2] = [
        0xa800_c063, // { r3 = dmpause }
        0xa601_c020, // { dmstart(r1) }
    ];
    let data = |random: &mut Random| DATA + random.below(0x1_8000) as u32;
    let count = 1 + random.below(3) as usize;
    let places: Vec<u32> = (0..count).map(|_| data(random) & !31).collect();
    let descriptors: Vec<[u32; 8]> = (0..count)
        .map(|index| {
            let next = places.get(index + 1).copied().unwrap_or(0);
            let (source, target) = match random.below(6) {
                0 => {
                    let offset = 4 * random.below(100) as u32;
                    (OTHER_CODE + offset, NEXT_CODE + offset)
                }
                _ => (data(random), data(random)),
            };
            if random.below(2) == 0 {
                let bytes = random.below(if source < DATA { 200 } else { 0x5000 }) as u32;
                return [next, bytes, source, target, 0, 0, 0, 0];
            }
            let (rows, width) = (random.below(80) as u32, random.below(300) as u32);
            let size = rows << 16 | width;
            let stride = |random: &mut Random| width + random.below(40) as u32;
            let strides = stride(random) << 16 | stride(random);
            [next, 1 << 24, source, target, 0, size, strides, 0]
        })
        .collect();
    for machine in machines {
        let endian = machine.cpu.endian;
        load_as(&machine.ram, COMMANDS_AT, &COMMANDS, endian);
        for (&place, words) in places.iter().zip(&descriptors) {
            load_as(&machine.ram, place, words, endian);
        }
        let before = machine.registers();
        let mut regs = before.clone();
        regs.r[1] = places[0];
        // The first command can fail, because it completes a transfer.
        for address in (COMMANDS_AT..).step_by(4).take(COMMANDS.len()) {
            regs.set_pc(address);
            let state = CpuState::hexagon(regs.clone());
            machine.cpu.update_state(&state).unwrap();
            machine.advance(1);
        }
        let state = CpuState::hexagon(before);
        machine.cpu.update_state(&state).unwrap();
        // The other processors can have no translation or an interrupt here.
        if machine.cpu.hvm.is_none() && machine.cpu.hardware().is_none() {
            assert_ne!(machine.cpu.dma().configuration(0), 0);
        }
    }
}

fn assert_same(machine: &Machine, interpreter: &Machine, label: &dyn Fn() -> String) {
    assert_eq!(machine.events, interpreter.events, "{}", label());
    let (state, expected) = (machine.state(), interpreter.state());
    assert_eq!(state.1, expected.1, "packets of {}", label());
    for (word, (a, b)) in state.0.iter().zip(&expected.0).enumerate() {
        assert_eq!(a, b, "word {word} of the registers of {}", label());
    }
    let (memory, expected) = (machine.memory(STREAM_RAM), interpreter.memory(STREAM_RAM));
    if memory != expected {
        let differs = (0..STREAM_RAM).find(|&at| memory[at] != expected[at]);
        panic!("memory at {differs:x?} of {}", label());
    }
    let equal = machine.cpu.hvm == interpreter.cpu.hvm;
    assert!(equal, "virtual processor of {}", label());
    let [traps, expected] = [machine, interpreter].map(|machine| machine.cpu.fp_traps());
    assert_eq!(traps, expected, "FP traps of {}", label());
    let [engine, expected] = [machine, interpreter].map(|machine| machine.cpu.dma());
    assert_eq!(engine, expected, "DMA engine of {}", label());
    if let (Some(a), Some(b)) = (machine.cpu.hardware(), interpreter.cpu.hardware())
        && a != b
    {
        let registers: Vec<_> = (0..128).filter(|&r| a.read(r) != b.read(r)).collect();
        let parts = [
            ("threads", a.threads != b.threads),
            ("vectors", a.hvx != b.hvx),
            ("devices", a.devices != b.devices),
            ("system", a.system != b.system),
            ("instruction cache", a.icache != b.icache),
            ("tags", a.tags != b.tags),
        ];
        let parts: Vec<_> = parts.iter().filter(|part| part.1).collect();
        panic!("{parts:?}, registers {registers:?} of {}", label());
    }
}

/// How long a slice lasts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slices {
    /// One turn, so the regions compare their code with memory in each.
    Short,
    /// Until the host changes memory or registers. The regions must then know
    /// about each store to their code.
    Long,
}

/// Run one random program in all engines. Returns the packets of the
/// interpreter, the packets in regions and the faults.
fn run(
    isa: HexagonIsa,
    stream: &Stream,
    (guest, endian, slices): (Guest, Endianness, Slices),
    seed: u64,
) -> [u64; 3] {
    let program = Program {
        ram: STREAM_RAM,
        mode: match guest {
            Guest::User => Mode::User,
            // Every event stays at its vector, { jump . }.
            Guest::Virtual => Mode::Virtual(&[0x5800_c000; 32], AddressSpace::Table(ROOT)),
            Guest::Monitor => Mode::Monitor(&[0x5800_c000; 32]),
        },
        endian,
        ..Program::new(isa, &[])
    };
    let mut random = Random(seed);
    let engines = [
        Engine::Interpreter,
        Engine::Regions,
        Engine::Regions,
        Engine::Regions,
        Engine::Verified,
    ];
    let mut machines = engines.map(|engine| program.start(engine));
    let mut tables = Random(seed);
    for index in 0..unusual::SPACES {
        let entries = page_table(true, &mut tables);
        for machine in machines.iter().filter(|_| guest == Guest::Virtual) {
            unusual::fill_space(&machine.ram, unusual::space(index), &entries, endian);
        }
    }
    for machine in &machines {
        stream.load(&machine.ram, endian);
    }
    machines[2].cpu.jit.region_options.simd = false;
    machines[2].cpu.jit.region_options.packets = 1 + random.below(9) as usize;
    // Regions use O0 unless a caller asks for another level.
    machines[3].cpu.jit.region_options.level = OptLevel::O2;
    machines[3].cpu.jit.region_options.single = true;
    let mut transfers = Random(!seed);
    // Another processor on the memory of one machine, whose regions order
    // their accesses for it. This memory can include the bank of a Monitor.
    let shared = 1 + transfers.below(3) as usize;
    let memory = Arc::clone(&machines[shared].cpu.mem);
    let _peer = HexagonVcpu::new(1, memory, isa, endian);
    assert!(machines[shared].cpu.shares_memory());
    let mut faults = 0;
    for slice in 0..48 {
        // Another state every few slices, often at another packet.
        if slice % 6 == 0 {
            guest.remap(&mut machines, stream.unusual, &mut random);
        } else if stream.unusual && random.below(3) == 0 {
            guest.switch(&mut machines, &mut random);
        }
        if slice % 3 == 0 {
            let regs = reseed(&machines[0].cpu.regs, stream, guest, &mut random);
            for machine in &mut machines {
                let state = CpuState::hexagon(regs.clone());
                machine.cpu.update_state(&state).unwrap();
            }
        }
        if has_dma(isa) && transfers.below(4) == 0 {
            start_transfer(machines.iter_mut(), &mut transfers);
        }
        let mut changed = true;
        let turns = match slices {
            Slices::Short => 1,
            Slices::Long => 12,
        };
        for turn in 0..turns {
            let pc = machines[0].cpu.regs.pc();
            let packets = 1 + random.below([1, 5, 40, 400][(slice + turn) % 4]);
            let results = machines.each_mut().map(|machine| match changed {
                true => machine.advance(packets),
                false => machine.go_on(packets),
            });
            let [interpreter, regions @ ..] = &machines;
            for (index, machine) in regions.iter().enumerate() {
                let label = || {
                    format!(
                        "regions {index} on {isa:?}, {guest:?}, {endian:?}, seed {seed:#x}, \
                         {slices:?} slice {slice}, turn {turn} of {packets} from {pc:#x}, {}",
                        stream.name()
                    )
                };
                assert_eq!(results[index + 1], results[0], "{}", label());
                assert_same(machine, interpreter, &label);
            }
            let stopped = machines
                .each_mut()
                .map(|machine| guest.resume(machine, stream, results[0]));
            changed = stopped[0];
            faults += u64::from(stopped[0]);
            for machine in &mut machines {
                machine.events.clear();
            }
        }
    }
    [
        machines[0].cpu.instruction_count(),
        machines[1].cpu.jit_stats().region_packets,
        faults,
    ]
}

/// Hardware threads of one core that run the same program.
const THREADS: u8 = 3;

/// A further thread, which changes the program of the others and never runs
/// it. Its own regions do not depend on the words that it stores.
///
/// ```text
/// { r0 = add(r0,r6) }
/// { r0 = and(r0,r7) }
/// { r4 = memw(r1+r0<<#0) }
/// { r5 = memw(r3+r0<<#0) }
/// { r5 = xor(r4,r5) }
/// { memw(r3+r0<<#0) = r5 }
/// { jump WRITER }
/// ```
const WRITER_CODE: [u32; 7] = [
    0xf300_c600,
    0xf100_c700,
    0x3a81_c004,
    0x3a83_c005,
    0xf164_c505,
    0x3b83_c005,
    0x59ff_fff4,
];
/// Addresses of the writer for the first 64 KiB of RAM, and the global entry
/// of the translation buffer with all permissions for them.
const WINDOW: u32 = 0x0f00_0000;
const WINDOW_ENTRY: u64 = 3 << 62 | (WINDOW as u64 >> 12) << 32 | 0xf7 << 24 | 4;
/// Its code, behind the event vectors.
const WRITER: u32 = 0x1d00;
/// The bits in which the words of `NEXT_CODE` and `OTHER_CODE` differ.
const DIFFERENCES: u32 = 0xb000;
const CHANGED_BYTES: u32 = 0x400;

fn load_writer(ram: &GuestMemoryMmap) {
    load(ram, WRITER, &WRITER_CODE);
    let word = |address: u32| -> u32 {
        let word: u32 = ram.read_obj(GuestAddress(address.into())).unwrap();
        u32::from_le(word)
    };
    for offset in (0..CHANGED_BYTES).step_by(4) {
        let difference = word(NEXT_CODE + offset) ^ word(OTHER_CODE + offset);
        load(ram, DIFFERENCES + offset, &[difference]);
    }
}

/// A turn of the writer in all engines, at random words. Only the writer gets
/// a new slice.
fn change_code(cores: &mut [(HexagonCore, Vec<Machine>)], random: &mut Random) {
    let mut regs = HexagonRegisters::default();
    regs.r[0] = (random.next() as u32) << 2;
    regs.r[1] = WINDOW + DIFFERENCES;
    regs.r[3] = WINDOW + NEXT_CODE;
    regs.r[6] = (random.next() as u32) << 2 | 4;
    regs.r[7] = CHANGED_BYTES - 4;
    regs.set_pc(WINDOW + WRITER);
    let packets = 1 + random.below(60);
    let state = CpuState::hexagon(regs);
    let mut expected = None;
    for (_, threads) in cores {
        let writer = &mut threads[usize::from(THREADS)];
        let hw = writer.cpu.hardware.as_deref_mut().expect("Monitor");
        hw.write(6, 0);
        writer.cpu.update_state(&state).unwrap();
        assert!(writer.advance(packets) && writer.events.is_empty());
        let result = (writer.state(), writer.memory(OTHER_CODE as usize));
        let pc = writer.cpu.regs.pc();
        assert_eq!(pc & !0xff, WINDOW + WRITER, "exception of the writer");
        assert!(*expected.get_or_insert_with(|| result.clone()) == result);
    }
}

/// The threads of a new core, whose peers are at their first vector.
fn start_threads(
    isa: HexagonIsa,
    count: u8,
    stream: &Stream,
    engine: Engine,
) -> (HexagonCore, Vec<Machine>) {
    let ram =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), STREAM_RAM)]).unwrap());
    stream.load(&ram, Endianness::Little);
    load(&ram, EVENTS, &[0x5800_c000; 32]);
    load_writer(&ram);
    let core = HexagonCore::new(isa, count).unwrap();
    let mut shared = core.try_lock().unwrap();
    shared.write(16, EVENTS);
    shared.select_threads(ThreadCommand::Start, Some(!0));
    drop(shared);
    let thread = |id| {
        let mut cpu = core.vcpu(id, Arc::clone(&ram), Endianness::Little).unwrap();
        cpu.jit.enabled = engine != Engine::Interpreter;
        cpu.jit.verify = engine == Engine::Verified;
        cpu.jit.region_threshold = 2;
        let mut regs = HexagonRegisters::default();
        regs.set_pc(EVENTS);
        cpu.set_state(&CpuState::hexagon(regs)).unwrap();
        Machine {
            ram: Arc::clone(&ram),
            cpu,
            events: Vec::new(),
        }
    };
    let mut threads: Vec<_> = (0..count.into()).map(thread).collect();
    for writer in &mut threads[THREADS.into()..] {
        assert!(writer.cpu.start_hardware_thread());
    }
    (core, threads)
}

/// Run one random program in the threads of a core, which take turns. They
/// share its translations, its instruction cache, two vector contexts and
/// all memory with the code. In long slices, a further thread changes the
/// code.
fn run_threads(isa: HexagonIsa, stream: &Stream, slices: Slices, seed: u64) -> [u64; 3] {
    let mut random = Random(seed);
    let engines = [
        Engine::Interpreter,
        Engine::Regions,
        Engine::Regions,
        Engine::Verified,
    ];
    let count = THREADS + u8::from(slices == Slices::Long);
    let mut cores = engines.map(|engine| start_threads(isa, count, stream, engine));
    for thread in &mut cores[2].1 {
        thread.cpu.jit.region_options.packets = 1 + random.below(9) as usize;
        thread.cpu.jit.region_options.level = OptLevel::O2;
    }
    let mut transfers = Random(!seed);
    let mut faults = 0;
    // The host changes the state of a thread less often in long slices.
    let pause = match slices {
        Slices::Short => 1,
        Slices::Long => 4,
    };
    // The threads that need a new slice.
    let mut changed = [true; THREADS as usize];
    for turn in 0..144 * pause {
        let id = random.below(THREADS.into()) as usize;
        if has_dma(isa) && transfers.below(8 * pause) == 0 {
            let threads = cores.iter_mut().map(|(_, threads)| &mut threads[id]);
            start_transfer(threads, &mut transfers);
            changed = [true; THREADS as usize];
        }
        if turn % (16 * pause) == 0 {
            let mut entries = translations(true, &mut random);
            if slices == Slices::Long {
                // The last ones do not have to fit.
                entries.insert(0, WINDOW_ENTRY);
            }
            let config = 1 | (random.below(2) as u32) << 1;
            for (core, _) in &cores {
                configure(&mut core.try_lock().unwrap(), &entries, config);
            }
            changed = [true; THREADS as usize];
        }
        if turn < 8 || random.below(6 * pause) == 0 {
            let status = monitor_status(&mut random) | (random.below(2) as u32) << 8;
            for (_, threads) in &mut cores {
                let hw = threads[id].cpu.hardware.as_deref_mut().expect("Monitor");
                hw.write(6, status);
            }
            changed[id] = true;
        }
        if turn < 8 || random.below(4 * pause) == 0 {
            let regs = &cores[0].1[id].cpu.regs;
            let regs = reseed(regs, stream, Guest::Monitor, &mut random);
            for (_, threads) in &mut cores {
                let state = CpuState::hexagon(regs.clone());
                threads[id].cpu.update_state(&state).unwrap();
            }
            changed[id] = true;
        }
        let packets = 1 + random.below([1, 5, 40, 400][turn as usize % 4]);
        let begins = changed[id] || slices == Slices::Short;
        let results = cores.each_mut().map(|(_, threads)| match begins {
            true => threads[id].advance(packets),
            false => threads[id].go_on(packets),
        });
        let [(_, interpreter), regions @ ..] = &cores;
        for (index, (_, threads)) in regions.iter().enumerate() {
            let label = || {
                format!(
                    "thread {id} of regions {index} on {isa:?}, seed {seed:#x}, {slices:?} \
                     slices, turn {turn} of {packets}, {}",
                    stream.name()
                )
            };
            assert_eq!(results[index + 1], results[0], "{}", label());
            assert_same(&threads[id], &interpreter[id], &label);
        }
        let stopped = (cores.each_mut())
            .map(|(_, threads)| Guest::Monitor.resume(&mut threads[id], stream, results[0]));
        changed[id] = stopped[0];
        faults += u64::from(stopped[0]);
        for (_, threads) in &mut cores {
            threads[id].events.clear();
        }
        if slices == Slices::Long && random.below(3) == 0 {
            change_code(&mut cores, &mut random);
        }
    }
    let sum = |threads: &[Machine], count: fn(&HexagonVcpu) -> u64| -> u64 {
        threads.iter().map(|thread| count(&thread.cpu)).sum()
    };
    [
        sum(&cores[0].1, |cpu| cpu.instruction_count()),
        sum(&cores[1].1, |cpu| cpu.jit_stats().region_packets),
        faults,
    ]
}

/// Compare unusual programs in the threads of a core.
fn threads(isa: HexagonIsa, version: u16, slices: Slices, count: u64, seed: u64) -> [u64; 3] {
    let pools = Pools::new(version);
    let mut filter = Filter::new(isa);
    let mut totals = [0; 3];
    for index in 0..count {
        let seed = seed ^ (index + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut random = Random(seed);
        let stream = Stream::new(&pools, &mut filter, Guest::Monitor, true, &mut random);
        for (total, value) in (totals.iter_mut()).zip(run_threads(isa, &stream, slices, seed)) {
            *total += value;
        }
    }
    let [packets, native, faults] = totals;
    println!(
        "[verify] seed={seed:#x} {isa:?} {slices:?} threads={THREADS} programs={count} \
         packets={packets} in regions={native} faults={faults}"
    );
    totals
}

#[test]
fn random_programs_in_the_threads_of_a_core_equal_the_interpreter() {
    for (isa, version, slices) in [
        (HexagonIsa::V5, 5, Slices::Short),
        (HexagonIsa::V66, 66, Slices::Short),
        (HexagonIsa::V69, 69, Slices::Short),
        (HexagonIsa::V5, 5, Slices::Long),
        (HexagonIsa::V69, 69, Slices::Long),
    ] {
        let seed = 0x9b05_688c_2b3e_6c1f ^ u64::from(version);
        let [packets, native, faults] = threads(isa, version, slices, 16, seed);
        assert!(native * 4 > packets, "{native} of {packets} packets");
        assert!(faults > 10, "{faults} on {isa:?}");
    }
}

/// The registers of a host are enough for every packet, no matter which guest
/// registers its region keeps in them. The census only has small regions.
#[test]
fn packets_with_native_code_have_it_in_every_region() {
    for (isa, version) in [
        (HexagonIsa::V5, 5),
        (HexagonIsa::V60, 60),
        (HexagonIsa::V69, 69),
    ] {
        let pools = Pools::new(version);
        let mut filter = Filter::new(isa);
        let (mut packets, mut native) = (0, 0);
        for seed in 1..40u64 {
            let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let stream = Stream::new(&pools, &mut filter, Guest::User, false, &mut random);
            let regs = HexagonRegisters::default();
            let fetch = |pc: u32| {
                let index = pc.checked_sub(stream.starts[0])? as usize / 4;
                let words = stream.words.get(index..)?;
                let last = words.iter().position(|w| matches!(w >> 14 & 3, 0 | 3))?;
                Some(std::array::from_fn(|n| (n <= last).then(|| words[n])))
            };
            let compile = |start, packets| {
                let options = Options {
                    packets,
                    ..Options::default()
                };
                Region::compile(isa, start, &regs, options, 0, &mut { fetch })
            };
            for &start in &stream.starts {
                packets += 1;
                if compile(start, 1).is_none() {
                    continue;
                }
                native += 1;
                let region = compile(start, Options::default().packets);
                let region = region.unwrap_or_else(|| panic!("{start:#x} of {}", stream.name()));
                for index in (0..region.packets().count()).filter(|&index| region.callout(index)) {
                    let pc = region.pc(index);
                    let alone = compile(pc, 1);
                    assert!(alone.is_none(), "{pc:#x} of {}", stream.name());
                }
            }
        }
        println!("[census] {isa:?} packets in larger regions={packets} native={native}");
        assert!(native * 100 > packets * 99);
    }
}

/// Packets of a random program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// All instructions with the same probability.
    Usual,
    /// Also those of [`unusual`].
    Unusual,
    /// Mostly accesses, several of which are near each other.
    Accesses,
}

fn streams(
    isa: HexagonIsa,
    version: u16,
    guest: (Guest, Endianness, Slices),
    kind: Kind,
    count: u64,
    seed: u64,
) -> [u64; 3] {
    let unusual = kind == Kind::Unusual;
    let pools = match kind {
        Kind::Usual | Kind::Unusual => Pools::new(version),
        Kind::Accesses => Pools::of_accesses(version),
    };
    let mut filter = Filter::new(isa);
    let mut totals = [0; 3];
    for index in 0..count {
        let seed = seed ^ (index + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut random = Random(seed);
        let stream = Stream::new(&pools, &mut filter, guest.0, unusual, &mut random);
        for (total, value) in (totals.iter_mut()).zip(run(isa, &stream, guest, seed)) {
            *total += value;
        }
    }
    let [packets, native, faults] = totals;
    println!(
        "[verify] seed={seed:#x} {isa:?} {guest:?} {kind:?} programs={count} packets={packets} \
         in regions={native} faults={faults}"
    );
    totals
}

#[test]
fn random_programs_equal_the_interpreter() {
    let mut all_faults = 0;
    for (isa, version) in [
        (HexagonIsa::V5, 5),
        (HexagonIsa::V60, 60),
        (HexagonIsa::V66, 66),
        (HexagonIsa::V68, 68),
        (HexagonIsa::V69, 69),
    ] {
        let seed = 0x3c6e_f372_fe94_f82b ^ u64::from(version);
        let guest = (Guest::User, Endianness::Little, Slices::Short);
        let [packets, native, faults] = streams(isa, version, guest, Kind::Usual, 12, seed);
        assert!(native * 2 > packets, "{native} of {packets} packets");
        all_faults += faults;
    }
    assert!(all_faults > 10, "{all_faults} faults");
}

#[test]
fn random_programs_with_random_translations_equal_the_interpreter() {
    for guest in [Guest::Virtual, Guest::Monitor] {
        for (isa, version) in [
            (HexagonIsa::V5, 5),
            (HexagonIsa::V65, 65),
            (HexagonIsa::V69, 69),
        ] {
            let seed = 0xa54f_f53a_5f1d_36f1 ^ u64::from(version);
            let guest = (guest, Endianness::Little, Slices::Short);
            let [packets, native, faults] = streams(isa, version, guest, Kind::Usual, 24, seed);
            assert!(native * 4 > packets, "{native} of {packets} packets");
            assert!(faults > 10, "{faults} on {isa:?}");
        }
    }
}

#[test]
fn unusual_random_programs_equal_the_interpreter() {
    for guest in [Guest::User, Guest::Virtual, Guest::Monitor] {
        for (isa, version) in [
            (HexagonIsa::V5, 5),
            (HexagonIsa::V65, 65),
            (HexagonIsa::V69, 69),
        ] {
            let seed = 0x510e_527f_ade6_82d1 ^ u64::from(version);
            let guest = (guest, Endianness::Little, Slices::Short);
            let [packets, native, faults] = streams(isa, version, guest, Kind::Unusual, 16, seed);
            assert!(native * 4 > packets, "{native} of {packets} packets");
            assert!(faults > 10, "{faults} on {isa:?}");
        }
    }
}

/// The code, the data and the page tables start with the most significant
/// byte. Accesses hit the pages in the frame and reach the vCPU in turns.
#[test]
fn random_big_endian_programs_equal_the_interpreter() {
    for (guest, kind) in [
        (Guest::User, Kind::Usual),
        (Guest::User, Kind::Unusual),
        (Guest::Virtual, Kind::Unusual),
        (Guest::Monitor, Kind::Unusual),
    ] {
        for (isa, version) in [
            (HexagonIsa::V5, 5),
            (HexagonIsa::V66, 66),
            (HexagonIsa::V69, 69),
        ] {
            let seed = 0x1f83_d9ab_fb41_bd6b ^ u64::from(version);
            let guest = (guest, Endianness::Big, Slices::Short);
            let [packets, native, _] = streams(isa, version, guest, kind, 12, seed);
            assert!(native * 4 > packets, "{native} of {packets} packets");
        }
    }
}

/// Programs of every kind and revision. `RAX_HEXAGON_SEED` holds the seed and
/// the number of programs, like in `12,40`. Without it, a run of all ignored
/// tests covers the programs of `1,20`.
#[test]
#[ignore = "takes a seed"]
fn random_programs_of_another_seed_equal_the_interpreter() {
    const REVISIONS: [(HexagonIsa, u16); 10] = [
        (HexagonIsa::V4, 4),
        (HexagonIsa::V5, 5),
        (HexagonIsa::V55, 55),
        (HexagonIsa::V60, 60),
        (HexagonIsa::V62, 62),
        (HexagonIsa::V65, 65),
        (HexagonIsa::V66, 66),
        (HexagonIsa::V67, 67),
        (HexagonIsa::V68, 68),
        (HexagonIsa::V69, 69),
    ];
    let text = std::env::var("RAX_HEXAGON_SEED").unwrap_or_else(|_| "1,20".to_owned());
    let (seed, count) = text.split_once(',').unwrap_or((&text, "1"));
    let seed: u64 = seed.parse().expect("seed");
    let count: u64 = count.parse().expect("number of programs");
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    for _ in 0..count {
        let (isa, version) = REVISIONS[random.below(10) as usize];
        let slices = [Slices::Short, Slices::Long][random.below(2) as usize];
        let guest = random.below(4) as usize;
        let seed = random.next();
        let Some(&guest) = [Guest::User, Guest::Virtual, Guest::Monitor].get(guest) else {
            threads(isa, version, slices, 1, seed);
            continue;
        };
        let endian = [Endianness::Little, Endianness::Big][random.below(2) as usize];
        let kind = [Kind::Usual, Kind::Unusual, Kind::Accesses][random.below(3) as usize];
        streams(isa, version, (guest, endian, slices), kind, 1, seed);
    }
}

/// Regions find the host page of an access once for all accesses that stay in
/// it, and keep it from one iteration to the next.
#[test]
fn random_programs_of_accesses_equal_the_interpreter() {
    for guest in [Guest::User, Guest::Virtual, Guest::Monitor] {
        for (isa, version) in [(HexagonIsa::V5, 5), (HexagonIsa::V69, 69)] {
            let seed = 0x6a09_e667_f3bc_c908 ^ u64::from(version);
            let guest = (guest, Endianness::Little, Slices::Long);
            let [packets, native, _] = streams(isa, version, guest, Kind::Accesses, 4, seed);
            assert!(native * 2 > packets, "{native} of {packets} packets");
        }
    }
}

/// Programs that change their code and their translations, without a new
/// slice in which the regions compare both.
#[test]
fn random_programs_in_long_slices_equal_the_interpreter() {
    for guest in [Guest::User, Guest::Virtual, Guest::Monitor] {
        for (isa, version) in [(HexagonIsa::V5, 5), (HexagonIsa::V69, 69)] {
            let seed = 0x5be0_cd19_137e_2179 ^ u64::from(version);
            let guest = (guest, Endianness::Little, Slices::Long);
            let [packets, native, faults] = streams(isa, version, guest, Kind::Unusual, 4, seed);
            assert!(native * 4 > packets, "{native} of {packets} packets");
            assert!(faults > 10, "{faults} on {isa:?}");
        }
    }
}
