//! `RAX_JIT_VERIFY` for Hexagon guests. Every packet of a region runs twice
//! from the same state, first in native code and then in the interpreter. The
//! registers and all pages that native code could write have to be equal.
use super::super::pages::Installed;
use super::accesses::Access;
use super::alone::{Served, Supplies};
use super::elements::store_directly;
use super::*;
use rax_contracts::VCpu;
use rax_smir::lower::cross::hexagon::region::Reservation;
use std::ops::Range;

/// Entries that one packet can be missing here, where it starts without any.
/// A gather or a scatter has 64 elements and one range.
const TRIAL_MISSES: u32 = MISSES + 65;

/// RAM before native code or a function of the vCPU could write to it. Images
/// can overlap.
pub(super) struct Image {
    host: *mut u8,
    before: Vec<u8>,
    native: Vec<u8>,
}

impl Image {
    /// The caller has found the bytes in readable and writable RAM. The vCPU
    /// keeps it alive, and no other CPU runs on it.
    fn take(host: *mut u8, bytes: usize) -> Self {
        let mut image = Self::replaced(host, vec![0; bytes]);
        image.before = image.read();
        image
    }

    /// The same for bytes that a store has replaced since then.
    pub(super) fn replaced(host: *mut u8, before: Vec<u8>) -> Self {
        Self {
            host,
            before,
            native: Vec::new(),
        }
    }

    fn read(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.before.len()];
        // SAFETY: See `take`.
        unsafe { atomic_ram::read_bytes_relaxed_ptr(self.host, &mut bytes) };
        bytes
    }

    /// Compare what native code left with the bytes that are there now.
    pub(super) fn compare(&self, label: impl Fn() -> String) {
        let interpreted = self.read();
        let count = interpreted.len();
        if let Some(index) = (0..count).find(|&i| self.native[i] != interpreted[i]) {
            let offset = (self.host as usize + index) % PAGE as usize;
            let shown = index..(index + 16).min(count);
            panic!(
                "{} left different memory at page offset {offset:#x}: native {:02x?}, \
                 interpreter {:02x?}",
                label(),
                &self.native[shown.clone()],
                &interpreted[shown],
            );
        }
    }

    /// Restore all bytes and keep what native code left in them.
    pub(super) fn swap_all(images: &mut [Self]) {
        for image in images.iter_mut() {
            image.native = image.read();
        }
        // A later image has what the earlier stores of the packet left.
        for image in images.iter().rev() {
            // SAFETY: See `take`.
            unsafe { atomic_ram::write_bytes_relaxed_ptr(image.host, &image.before) };
        }
    }
}

/// Memory that a packet changes in native code or through the vCPU.
#[derive(Default)]
struct Trial {
    images: Vec<Image>,
    /// Host addresses that the vCPU stores to behind the packet. Native code
    /// has not compared them with its reservation.
    stored: Vec<Range<usize>>,
}

impl HexagonVcpu {
    /// Do the access that the packet has just stopped at, like for one that
    /// runs alone. The error says why the packet needs the vCPU.
    fn try_access(
        &mut self,
        regions: &mut Regions,
        at: Position,
        miss: Miss,
        supplies: &mut Supplies,
        trial: &mut Trial,
    ) -> std::result::Result<(), Stop> {
        match self.supply(regions, at, miss, supplies) {
            Some(Served::Yes) => {}
            Some(Served::Refused(error)) => return Err(Stop::Fault(at, error)),
            Some(Served::No) => return Err(Stop::Access(at, miss)),
            None => return Err(Stop::Packet(at)),
        }
        if let Some((logical, bytes)) = supplies.accesses.last().and_then(Access::direct) {
            let host = atomic_ram::contiguous_host_ptr(&self.mem, logical, bytes);
            let host = host.ok_or(Stop::Packet(at))?;
            trial.images.push(Image::take(host, bytes));
        }
        Ok(())
    }

    /// Store what a packet has left for the vCPU, without a report.
    fn finish_stores(&self, regions: &Regions, supplies: &Supplies, trial: &mut Trial) {
        let frame = &regions.space.frame;
        let mut store = |logical, data: &[u8], add| {
            let host = atomic_ram::contiguous_host_ptr(&self.mem, logical, data.len());
            let host = host.expect("bytes of RAM");
            trial.images.push(Image::take(host, data.len()));
            trial.stored.push(host as usize..host as usize + data.len());
            // SAFETY: `supply` has found the bytes in writable RAM, and no other
            // CPU runs on it.
            unsafe { store_directly(host, data, add) };
        };
        for access in &supplies.accesses {
            if let Some(copy) = access.copy(frame) {
                for (logical, data) in access.stores(&copy) {
                    store(logical, data, false);
                }
            }
        }
        if let Some(scatter) = &supplies.scatter {
            let elements = frame.deferred_elements();
            for ((logical, _), data) in scatter.ranges().zip(scatter.data(&elements)) {
                store(logical, data, scatter.adds());
            }
        }
    }

    /// Run one packet in native code from the current registers. The error says
    /// why it needs the vCPU. No memory changed in that case.
    fn trial(
        &mut self,
        regions: &mut Regions,
        at: Position,
        trial: &mut Trial,
    ) -> std::result::Result<HexagonRegisters, Stop> {
        let mut supplies = None;
        let registers = self.trial_packet(regions, at, trial, &mut supplies);
        if registers.is_ok()
            && let Some(supplies) = &supplies
        {
            self.finish_stores(regions, supplies, trial);
        }
        regions.space.frame.end_service();
        registers
    }

    fn trial_packet(
        &mut self,
        regions: &mut Regions,
        at: Position,
        trial: &mut Trial,
        supplies: &mut Option<Supplies>,
    ) -> std::result::Result<HexagonRegisters, Stop> {
        regions.space.frame.clear_pages();
        self.stage(regions, at.region);
        let mut misses = 0;
        let (pc, trapped) = loop {
            let (_, retired, exit) = regions.run(at, 1).ok_or(Stop::Packet(at))?;
            match (retired, exit) {
                (1, RegionExit::Leave { pc } | RegionExit::Budget { pc }) => break (pc, false),
                (1, RegionExit::Packet { index, .. }) => {
                    break (regions.region(at.region).pc(index), false);
                }
                (1, RegionExit::Switch { pc, trap }) => break (pc, trap),
                (0, RegionExit::Packet { miss, .. }) => {
                    let miss: Miss = miss.ok_or(Stop::Packet(at))?;
                    misses += 1;
                    if misses > TRIAL_MISSES {
                        // Its range does not fit into one mapping.
                        return Err(Stop::Access(at, miss));
                    }
                    let is_page = matches!(miss.need, Need::Page(_));
                    if let Some(supplies) = supplies.as_mut().filter(|_| is_page) {
                        self.try_access(regions, at, miss, supplies, trial)?;
                        continue;
                    }
                    let images = &mut trial.images;
                    match self.install(regions, miss) {
                        Some(Installed::Page { host, write: true }) => {
                            if images.iter().all(|image| image.host != host) {
                                images.push(Image::take(host, PAGE as usize));
                            }
                        }
                        Some(_) => {}
                        None if supplies.is_some() => return Err(Stop::Access(at, miss)),
                        None => {
                            // The packet starts again, without the table.
                            images.clear();
                            regions.space.frame.expect_accesses();
                            *supplies = Some(Supplies::default());
                        }
                    }
                }
                other => {
                    panic!("[RAX_JIT_VERIFY] Hexagon region returned {other:?} for one packet")
                }
            }
        };
        let mut registers = self.regs.clone();
        let frame = &regions.space.frame;
        frame.store(&mut registers, regions.changed);
        frame.store_vectors(&mut registers, regions.changed);
        // The packet counts itself, as in `retire_native`.
        let packets = regions.written_count().unwrap_or(self.packet_count());
        let counted = self.packet_count_step() * u64::from(!trapped);
        let packets = packets.wrapping_add(counted);
        registers.c[18] = packets as u32;
        registers.c[19] = (packets >> 32) as u32;
        registers.set_pc(pc);
        Ok(registers)
    }

    /// Execute the packet at `at` in both engines. The interpreter's result
    /// stays in effect.
    pub(super) fn verify_packet(
        &mut self,
        regions: &mut Regions,
        at: Position,
        steps: &mut u64,
    ) -> Stop {
        let mut trial = Trial::default();
        // Native code tests and replaces a reservation in the frame.
        let reserves = regions.region(at.region).reserves(at.packet);
        let monitor = self.monitor.get().filter(|_| reserves);
        if reserves {
            if let Some((host, bytes)) = self.reserved_bytes() {
                regions.space.frame.set_reservation(Reservation {
                    host,
                    address: 0,
                    bytes: bytes as u32,
                });
            }
            self.monitor.clear();
        }
        // Other packets do not know the reservation of the vCPU.
        let admitted = regions.stores() && self.monitor.get().is_none();
        regions.space.frame.admit_locks(admitted);
        let native = self.trial(regions, at, &mut trial);
        let Trial { mut images, stored } = trial;
        let is_stored = |bytes: &Reservation| {
            let end = bytes.host + bytes.bytes as usize;
            stored
                .iter()
                .any(|range| range.start < end && bytes.host < range.end)
        };
        let reserved = (regions.space.frame.take_reservation()).filter(|bytes| !is_stored(bytes));
        if let Some(reservation) = monitor {
            self.monitor.mark(reservation.address, reservation.size);
        }
        // The frame is ahead of the vCPU, which executes the packet again. A
        // timer can raise a line behind it.
        let expires = self.packets_until_event() <= 1;
        let events = Registers {
            supervisor: if expires {
                regions.events.supervisor & !Registers::VOLATILE
            } else {
                regions.events.supervisor
            },
            ..Registers::default()
        };
        let system: Vec<_> = regions
            .changed
            .system()
            .chain(events.system())
            // IAD shows the same.
            .filter(|&register| register != SystemRegister::Answered)
            .map(|register| (register, regions.space.frame.system(register)))
            .collect();
        regions.loaded = false;
        regions.changed = Registers::default();
        regions.vectors = Registers::default();
        regions.system = Registers::default();
        regions.space.frame.clear_pages();
        let mut native = match native {
            Ok(native) => native,
            Err(stop) => return stop,
        };
        Image::swap_all(&mut images);
        let pc = self.regs.pc();
        let packets = self.instruction_count();
        let result = self.step_counted();
        let label = || {
            let (_, words) = regions
                .region(at.region)
                .packets()
                .nth(at.packet)
                .expect("packet of the region");
            format!("[RAX_JIT_VERIFY] Hexagon packet {words:08x?} at {pc:#010x}")
        };
        assert!(
            matches!(result, Ok(None)) && self.instruction_count() == packets.wrapping_add(1),
            "{} retired in native code, but the interpreter returned {result:?}",
            label()
        );
        // Regions do not touch the clocks. The vCPU advances them.
        for index in [14, 15, 30, 31] {
            native.c[index] = self.regs.c[index];
        }
        let mut found = differences(&native, &self.regs);
        for (register, value) in system {
            let expected = self.system_register(register);
            if value != expected {
                found.push(format!(
                    "{register:?}: native {value:#x}, interpreter {expected:#x}"
                ));
            }
        }
        assert!(
            found.is_empty(),
            "{} has different results:\n  {}",
            label(),
            found.join("\n  ")
        );
        if reserves {
            let native = reserved.map(|bytes| (bytes.host, bytes.bytes as usize));
            let interpreted = self.reserved_bytes();
            assert_eq!(native, interpreted, "reservation of {}", label());
        }
        for image in &images {
            image.compare(label);
        }
        self.jit.stats.verified_packets += 1;
        *steps += 1;
        Stop::Again
    }
}

pub(super) fn differences(
    native: &HexagonRegisters,
    interpreter: &HexagonRegisters,
) -> Vec<String> {
    fn compare<T: PartialEq + std::fmt::LowerHex>(
        result: &mut Vec<String>,
        name: &str,
        native: &[T],
        interpreter: &[T],
    ) {
        for (index, (a, b)) in native.iter().zip(interpreter).enumerate() {
            if a != b {
                result.push(format!("{name}{index}: native {a:#x}, interpreter {b:#x}"));
            }
        }
    }
    let mut result = Vec::new();
    compare(&mut result, "R", &native.r, &interpreter.r);
    compare(&mut result, "P", &native.p, &interpreter.p);
    compare(&mut result, "C", &native.c, &interpreter.c);
    for index in 0..32 {
        let name = format!("V{index}.uw");
        compare(&mut result, &name, &native.v[index], &interpreter.v[index]);
    }
    for index in 0..4 {
        let name = format!("Q{index}.uw");
        compare(&mut result, &name, &native.q[index], &interpreter.q[index]);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::code::Page;
    use super::*;
    use rax_core::guest::{Endianness, HexagonIsa};
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    /// Verify one packet of a region that was compiled from another word than
    /// the one in memory.
    fn verify(native: u32, interpreted: u32) {
        const CODE: u32 = 0x1000;
        let ram =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
        ram.write_obj(interpreted.to_le(), GuestAddress(CODE.into()))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, ram, HexagonIsa::V68, Endianness::Little);
        cpu.regs.r[0] = 5;
        cpu.regs.r[1] = 0x3000;
        cpu.regs.set_pc(CODE);
        let options = Options {
            single: true,
            ..Options::default()
        };
        let mut fetch = |pc| (pc == CODE).then_some([Some(native), None, None, None]);
        let region = Region::compile(HexagonIsa::V68, CODE, &cpu.regs, options, 0, &mut fetch);
        let mut regions = Regions::new(&cpu);
        let host = cpu.code_page(CODE, &mut regions).expect("RAM");
        let region = region.expect("region of one packet");
        let pages = vec![Page::new(CODE, host)];
        let compiled = Compiled::new(region, pages, HexagonIsa::V68, Endianness::Little);
        regions.compiled.push(Some(compiled));
        let at = Position {
            region: 0,
            packet: 0,
        };
        let mut steps = 0;
        let stop = cpu.verify_packet(&mut regions, at, &mut steps);
        assert!(matches!(stop, Stop::Again));
        assert_eq!((steps, cpu.jit.stats.verified_packets), (1, 1));
    }

    const ADD_ONE: u32 = 0xb000_c020; // { r0 = add(r0,#1) }
    const STORE: u32 = 0xa181_c000; // { memw(r1+#0) = r0 }

    #[test]
    fn equal_packets_pass() {
        verify(ADD_ONE, ADD_ONE);
        verify(STORE, STORE);
    }

    #[test]
    #[should_panic(expected = "R0: native 0x7, interpreter 0x6")]
    fn another_register_value_is_reported() {
        verify(0xb000_c040, ADD_ONE); // { r0 = add(r0,#2) }
    }

    #[test]
    #[should_panic(expected = "different memory at page offset 0x0")]
    fn another_stored_word_is_reported() {
        verify(0xa181_c001, STORE); // { memw(r1+#4) = r0 }
    }
}
