//! `RAX_JIT_VERIFY` for Hexagon guests. Every packet of a region runs twice
//! from the same state, first in native code and then in the interpreter. The
//! registers and all pages that native code could write have to be equal.
use super::super::pages::Installed;
use super::*;
use rax_contracts::VCpu;
use rax_smir::lower::cross::hexagon::region::{Miss, Reservation};

/// Entries that one packet can be missing here, where it starts without any.
/// A gather or a scatter has 64 elements and one range.
const TRIAL_MISSES: u32 = MISSES + 65;

/// Contents of a page before native code could write to it.
struct Image {
    host: *mut u8,
    bytes: Vec<u8>,
}

impl Image {
    fn take(host: *mut u8) -> Self {
        Self {
            host,
            bytes: read_page(host),
        }
    }

    /// Restore the page and return what native code left in it.
    fn swap(&mut self) {
        let native = read_page(self.host);
        // SAFETY: `install_page` returned the page as writable RAM, which
        // the vCPU keeps alive. No other CPU runs on this memory.
        unsafe { atomic_ram::write_bytes_relaxed_ptr(self.host, &self.bytes) };
        self.bytes = native;
    }
}

fn read_page(host: *mut u8) -> Vec<u8> {
    let mut bytes = vec![0; PAGE as usize];
    // SAFETY: `install_page` found the whole page in readable RAM.
    unsafe { atomic_ram::read_bytes_relaxed_ptr(host, &mut bytes) };
    bytes
}

impl HexagonVcpu {
    /// Run one packet in native code from the current registers. None if it
    /// needs the vCPU. No memory changed in that case.
    fn trial(
        &mut self,
        regions: &mut Regions,
        at: Position,
        images: &mut Vec<Image>,
    ) -> Option<HexagonRegisters> {
        regions.space.frame.clear_pages();
        self.stage(regions, at.region);
        let mut misses = 0;
        let pc = loop {
            let (_, retired, exit) = regions.run(at, 1)?;
            match (retired, exit) {
                (1, RegionExit::Leave { pc } | RegionExit::Budget { pc }) => break pc,
                (1, RegionExit::Packet { index, .. }) => break regions.region(at.region).pc(index),
                (0, RegionExit::Packet { miss, .. }) => {
                    let miss: Miss = miss?;
                    misses += 1;
                    if misses > TRIAL_MISSES {
                        return None;
                    }
                    if let Installed::Page { host, write: true } = self.install(regions, miss)?
                        && images.iter().all(|image| image.host != host)
                    {
                        images.push(Image::take(host));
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
        registers.set_pc(pc);
        Some(registers)
    }

    /// Execute the packet at `at` in both engines. The interpreter's result
    /// stays in effect.
    pub(super) fn verify_packet(
        &mut self,
        regions: &mut Regions,
        at: Position,
        steps: &mut u64,
    ) -> Stop {
        let mut images = Vec::new();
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
        let admitted = reserves && regions.stores();
        regions.space.frame.admit_locks(admitted);
        let native = self.trial(regions, at, &mut images);
        let reserved = regions.space.frame.take_reservation();
        if let Some(reservation) = monitor {
            self.monitor.mark(reservation.address, reservation.size);
        }
        // The frame is ahead of the vCPU, which executes the packet again.
        let system: Vec<_> = regions
            .changed
            .system()
            .map(|register| (register, regions.space.frame.system(register)))
            .collect();
        regions.loaded = false;
        regions.changed = Registers::default();
        regions.vectors = Registers::default();
        regions.system = Registers::default();
        regions.space.frame.clear_pages();
        let Some(mut native) = native else {
            return Stop::Packet(at);
        };
        for image in &mut images {
            image.swap();
        }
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
        // Regions do not touch the counters. The vCPU advances them.
        for index in [14, 15, 18, 19, 30, 31] {
            native.c[index] = self.regs.c[index];
        }
        let mut differences = differences(&native, &self.regs);
        for (register, value) in system {
            let expected = self.system_register(register);
            if value != expected {
                differences.push(format!(
                    "{register:?}: native {value:#x}, interpreter {expected:#x}"
                ));
            }
        }
        assert!(
            differences.is_empty(),
            "{} has different results:\n  {}",
            label(),
            differences.join("\n  ")
        );
        if reserves {
            let native = reserved.map(|bytes| (bytes.host, bytes.bytes as usize));
            let interpreted = self.reserved_bytes();
            assert_eq!(native, interpreted, "reservation of {}", label());
        }
        for image in &images {
            let interpreted = read_page(image.host);
            if let Some(offset) = (0..PAGE as usize).find(|&i| image.bytes[i] != interpreted[i]) {
                panic!(
                    "{} left different memory at page offset {offset:#x}: native {:02x?}, \
                     interpreter {:02x?}",
                    label(),
                    &image.bytes[offset..(offset + 16).min(PAGE as usize)],
                    &interpreted[offset..(offset + 16).min(PAGE as usize)],
                );
            }
        }
        self.jit.stats.verified_packets += 1;
        *steps += 1;
        Stop::Again
    }
}

fn differences(native: &HexagonRegisters, interpreter: &HexagonRegisters) -> Vec<String> {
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
        let compiled = Compiled::new(region, vec![Page::new(CODE, host)], Endianness::Little);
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
