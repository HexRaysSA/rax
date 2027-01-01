//! Regions of the vCPU against the interpreter.
use super::*;
use rax_core::guest::{Endianness, HexagonIsa};
use rax_state::snapshot::{CpuState, HexagonRegisters};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

mod accesses;
#[cfg(target_arch = "x86_64")]
mod baseline;
mod batches;
mod blocks;
mod census;
mod clusters;
mod counters;
mod cycles;
mod elements;
mod encodings;
mod events;
mod faults;
mod floats;
mod forwarding;
mod kernels;
mod loops;
mod programs;
mod reservations;
mod runs;
mod samples;
mod services;
mod speed;
mod stores;
mod streams;
mod system;
mod threads;
mod unusual;
mod windows;

const CODE: u32 = 0x1000;
const DATA: u32 = 0x2_0000;
const RAM: usize = 0x40_0000;

/// Reproducible values (xorshift64*).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// A word that is often at a boundary of some operand width.
    fn word(&mut self) -> u32 {
        const EDGES: [u32; 12] = [
            0,
            1,
            0xffff_ffff,
            0x7fff_ffff,
            0x8000_0000,
            0x7fff_8000,
            0x8000_7fff,
            0x0000_ffff,
            0x8080_8080,
            0x7f7f_7f7f,
            0x3f80_0000,
            0x7fc0_0001,
        ];
        match self.below(3) {
            0 => EDGES[self.below(EDGES.len() as u64) as usize],
            _ => self.next() as u32,
        }
    }
}

/// The seed and the number of programs in `RAX_HEXAGON_SEED`, like in `12,40`.
/// The ignored tests that take them also run without the variable.
fn chosen_seed() -> (u64, u64) {
    let text = std::env::var("RAX_HEXAGON_SEED").unwrap_or_else(|_| "1,20".to_owned());
    let (seed, count) = text.split_once(',').unwrap_or((&text, "1"));
    let seed: u64 = seed.parse().expect("seed");
    let count = count.parse().expect("number of programs");
    // `Random` never leaves zero.
    (seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).max(1), count)
}

fn memory() -> Arc<GuestMemoryMmap> {
    Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), RAM)]).unwrap())
}

fn load(ram: &GuestMemoryMmap, address: u32, words: &[u32]) {
    load_as(ram, address, words, Endianness::Little);
}

/// Write words for a processor with this order of the bytes.
fn load_as(ram: &GuestMemoryMmap, address: u32, words: &[u32], endian: Endianness) {
    for (index, word) in words.iter().enumerate() {
        let address = GuestAddress(u64::from(address) + 4 * index as u64);
        let bytes = match endian {
            Endianness::Little => word.to_le_bytes(),
            Endianness::Big => word.to_be_bytes(),
        };
        ram.write_slice(&bytes, address).unwrap();
    }
}

/// Values for all registers that instructions can use. The general registers
/// hold aligned addresses of RAM if `addresses` is set.
fn registers(random: &mut Random, addresses: bool) -> HexagonRegisters {
    let mut regs = HexagonRegisters::default();
    for r in &mut regs.r {
        *r = if addresses {
            DATA + random.below(0x1000) as u32 * 8
        } else {
            random.word()
        };
    }
    for p in &mut regs.p {
        *p = [0, 0xff, 1, 0xfe, random.next() as u8][random.below(5) as usize];
    }
    let p = regs.p;
    regs.c[4] = u32::from_le_bytes(p);
    // Loops, modifiers and circular buffers with small steps.
    regs.c[0] = CODE + 0x40;
    regs.c[1] = random.below(4) as u32;
    regs.c[2] = CODE + 0x80;
    regs.c[3] = random.below(4) as u32;
    regs.c[6] = 0x0004_0000 | random.below(256) as u32 * 8;
    regs.c[7] = 0x0008_0000 | random.below(256) as u32 * 8;
    regs.c[8] = random.next() as u32 & 0x00c0_033f;
    regs.c[11] = DATA + 0x2000;
    regs.c[12] = DATA;
    regs.c[13] = DATA + 0x400;
    regs.c[17] = random.next() as u32;
    for word in regs.v.iter_mut().flatten() {
        *word = random.word();
    }
    for word in regs.q.iter_mut().flatten() {
        *word = random.word();
    }
    regs.set_pc(CODE);
    regs
}

/// Packets that a CPU has executed in regions, also if the environment lets
/// `RAX_JIT_VERIFY` repeat them.
fn native_packets(cpu: &HexagonVcpu) -> u64 {
    let stats = cpu.jit_stats();
    stats.region_packets + stats.verified_packets
}

fn cpu(ram: &Arc<GuestMemoryMmap>, isa: HexagonIsa, regs: &HexagonRegisters) -> HexagonVcpu {
    cpu_as(ram, isa, Endianness::Little, regs)
}

/// A processor whose regions are compiled at the first visit.
fn cpu_as(
    ram: &Arc<GuestMemoryMmap>,
    isa: HexagonIsa,
    endian: Endianness,
    regs: &HexagonRegisters,
) -> HexagonVcpu {
    let mut cpu = HexagonVcpu::new(0, Arc::clone(ram), isa, endian);
    cpu.jit.region_threshold = 1;
    cpu.set_state(&CpuState::hexagon(regs.clone())).unwrap();
    cpu
}
