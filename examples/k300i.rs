//! Bounded, direct-interpreter boot of the K300i R2AE033 main firmware.
//! Uses the guest's own OSE log, SVC vector and filesystem server as witnesses.
//! This is an identity-mapped startup model. It does not enforce MMU permissions.
#[path = "k300i/volume.rs"]
mod volume;

use std::collections::HashMap;
use std::process::ExitCode;

use rax::config::Aarch32Isa;
use rax::isa::arm::ExecutionState;
use rax::isa::arm::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError};
use rax::isa::arm::aarch32::instructions::{ExceptionType, ExecResult, Executor};
use rax::isa::arm::decoder::Decoder;
use sha2::{Digest, Sha256};

const IMAGE_HASH: &str = "49c6dae557f34531eb0bbee6263f803025e9c856f0c8a41b8f321043a632da96";
const FLASH: u32 = 0x4400_0000;
const RAM: u32 = 0x4c00_0000;
const BUDGET: u32 = 20_000_000;
const FS_START: u32 = 0x44d0_0000;
const FS_END: u32 = 0x4600_0000;
const UNCONFIGURED: &[u8] = b"FS: The file system has not been configured, please do so.";

#[derive(Default)]
enum FlashMode {
    #[default]
    Array,
    Query,
    Id,
    Program(u32),
    Erase(u32),
    Status(u8),
    Lock,
    Count(u32),
    Buffer {
        start: u32,
        length: usize,
        bytes: Vec<u8>,
    },
}

// Synthetic x16 Intel-style CFI responses for the reads issued by the RAM
// driver at 0x4c00_0752. One erase region, 256 blocks of 128 KiB each.
fn query(index: u32) -> u8 {
    match index {
        0x10 => b'Q',
        0x11 => b'R',
        0x12 => b'Y',
        0x13 => 1,
        0x15 => 0x40,
        0x1b => 0x27,
        0x1c => 0x36,
        0x1f => 6,
        0x20 => 8,
        0x21 => 10,
        0x23..=0x25 => 3,
        0x27 => 25,
        0x28 => 1,
        0x2a => 6, // The driver at 0xbfe4 checks for a 64-byte buffer.
        0x2c => 1,
        0x2d => 255,
        0x30 => 2,
        0x40 => b'P',
        0x41 => b'R',
        0x42 => b'I',
        0x43 => b'1',
        0x44 => b'3',
        _ => 0,
    }
}

struct Bus {
    flash: Vec<u8>,
    mode: FlashMode,
    ram: Vec<u8>,
    // Low vectors, TCM, SRAM and unimplemented device registers retain writes.
    sparse: HashMap<u32, u8>,
}

impl Bus {
    fn new(mut flash: Vec<u8>) -> Self {
        flash.resize(32 << 20, 0xff);
        let sparse = (0..4096)
            .map(|address| (address, flash[address as usize]))
            .collect();
        Self {
            flash,
            mode: FlashMode::Array,
            ram: vec![0; 8 << 20],
            sparse,
        }
    }

    fn get(&self, address: u32) -> u8 {
        match address {
            // 0x444541d0 polls bit 0 after writing 0x810.
            0xf909_f800 => self.sparse.get(&address).copied().unwrap_or(0) | 1,
            // Transfer complete with START/STOP clear (0x446caf08..0x446caf52).
            0xf904_0002 => 8,
            FLASH..=0x45ff_ffff => {
                let offset = address - FLASH;
                if address >= FS_START {
                    if matches!(self.mode, FlashMode::Count(_)) {
                        return if offset & 1 == 0 { 0x80 } else { 0 };
                    }
                    if let FlashMode::Status(status) = self.mode {
                        return if address & 1 == 0 { status } else { 0 };
                    }
                }
                if offset < 512 {
                    match self.mode {
                        // Both 0x98 and the second driver's 0x90 probe at 0xbe64 read QRY.
                        FlashMode::Query | FlashMode::Id if offset >= 0x20 => {
                            return if offset & 1 == 0 {
                                query(offset / 2)
                            } else {
                                0
                            };
                        }
                        FlashMode::Id => {
                            return match offset {
                                0 => 0x89,
                                2 => 0x1d,
                                _ => 0,
                            };
                        }
                        _ => {}
                    }
                }
                self.flash[offset as usize]
            }
            RAM..=0x4c7f_ffff => self.ram[(address - RAM) as usize],
            _ => self.sparse.get(&address).copied().unwrap_or(0),
        }
    }

    fn put(&mut self, address: u32, value: u8) {
        match address {
            FLASH..=0x45ff_ffff => {
                // The main image only responds to identification and query commands.
                if address & 1 == 0 {
                    self.mode = match (address, value) {
                        (0x4400_00aa, 0x98) => FlashMode::Query,
                        (FLASH, 0x90) => FlashMode::Id,
                        _ => FlashMode::Array,
                    };
                }
            }
            RAM..=0x4c7f_ffff => self.ram[(address - RAM) as usize] = value,
            _ => {
                self.sparse.insert(address, value);
            }
        }
    }

    // Program and erase the in-memory SEMC and GDFS regions. Startup
    // issues x16 commands from ITCM at 0xb8c4 and 0xb978. No host writeback.
    fn flash_command(&mut self, address: u32, value: u16) {
        let offset = (address - FLASH) as usize;
        self.mode = match (std::mem::take(&mut self.mode), value) {
            // ITCM 0xb8e8..0xb960 writes count minus one, consecutive
            // halfwords, then confirms at the original address.
            (FlashMode::Count(start), n)
                if address == start && n < 32 && (address & 63) + 2 * (u32::from(n) + 1) <= 64 =>
            {
                FlashMode::Buffer {
                    start,
                    length: 2 * (usize::from(n) + 1),
                    bytes: Vec::new(),
                }
            }
            (
                FlashMode::Buffer {
                    start,
                    length,
                    mut bytes,
                },
                _,
            ) if bytes.len() < length && address == start + bytes.len() as u32 => {
                bytes.extend_from_slice(&value.to_le_bytes());
                FlashMode::Buffer {
                    start,
                    length,
                    bytes,
                }
            }
            (
                FlashMode::Buffer {
                    start,
                    length,
                    bytes,
                },
                0xd0,
            ) if bytes.len() == length && address == start => {
                for (cell, byte) in self.flash[offset..offset + length].iter_mut().zip(bytes) {
                    *cell &= byte;
                }
                FlashMode::Status(0x80)
            }
            (FlashMode::Count(_) | FlashMode::Buffer { .. }, _) => FlashMode::Status(0xb0),
            (_, 0xe8) => FlashMode::Count(address),
            (FlashMode::Program(target), _) if target == address => {
                for (cell, byte) in self.flash[offset..offset + 2]
                    .iter_mut()
                    .zip(value.to_le_bytes())
                {
                    *cell &= byte;
                }
                FlashMode::Status(0x80)
            }
            (FlashMode::Erase(target), 0xd0) if target == address => {
                let base = offset & !0x1ffff;
                self.flash[base..base + 0x20000].fill(0xff);
                FlashMode::Status(0x80)
            }
            (FlashMode::Lock, 0x01 | 0xd0) => FlashMode::Status(0x80),
            (_, 0xff) => FlashMode::Array,
            (_, 0x40) => FlashMode::Program(address),
            (_, 0x20) => FlashMode::Erase(address),
            (_, 0x60) => FlashMode::Lock,
            (_, 0x50 | 0x70) => FlashMode::Status(0x80),
            _ => FlashMode::Status(0xb0),
        };
    }

    // One deterministic scheduler tick per WFI. The guest dispatcher in
    // low memory (0x564) maps cascade 28 + source 25 to OSE interrupt 0x8e.
    fn tick(&mut self) -> Access<()> {
        self.write_byte(0xf905_0000, self.get(0xf905_0000).wrapping_add(1))?;
        self.write_word(0xfb02_0110, 28)?;
        self.write_word(0xfb02_0210, 25)?;
        self.write_word(0xfb02_0200, 1 << 25)?;
        self.write_word(0xfb02_0100, 1 << 28)
    }

    fn log(&self) -> &[u8] {
        let buffer = &self.ram[0x60e04..0x64e04];
        buffer.split(|&byte| byte == 0).next().unwrap_or_default()
    }
}

type Access<T> = Result<T, MemoryError>;

impl ArmMemory for Bus {
    fn read_byte(&self, a: u32) -> Access<u8> {
        Ok(self.get(a))
    }
    fn read_halfword(&self, a: u32) -> Access<u16> {
        Ok(u16::from_le_bytes(std::array::from_fn(|i| {
            self.get(a.wrapping_add(i as u32))
        })))
    }
    fn read_word(&self, a: u32) -> Access<u32> {
        Ok(u32::from_le_bytes(std::array::from_fn(|i| {
            self.get(a.wrapping_add(i as u32))
        })))
    }
    fn write_byte(&mut self, a: u32, v: u8) -> Access<()> {
        self.put(a, v);
        Ok(())
    }
    fn write_halfword(&mut self, a: u32, v: u16) -> Access<()> {
        if (FS_START..FS_END).contains(&a) {
            if a & 1 != 0 {
                return Err(MemoryError::Unaligned(a));
            }
            self.flash_command(a, v);
            return Ok(());
        }
        for (i, b) in v.to_le_bytes().into_iter().enumerate() {
            self.put(a.wrapping_add(i as u32), b)
        }
        Ok(())
    }
    fn write_word(&mut self, a: u32, v: u32) -> Access<()> {
        for (i, b) in v.to_le_bytes().into_iter().enumerate() {
            self.put(a.wrapping_add(i as u32), b)
        }
        Ok(())
    }
}

fn boot(bus: &mut Bus, budget: u32, continue_boot: bool) -> Result<(), String> {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    let mut decoder = Decoder::new(ExecutionState::Aarch32);
    let mut calls = 0;
    let mut pending = false;
    let mut ticks = 0;
    let mut handlers = 0;
    let mut mounted = false;
    for count in 1..=budget {
        if pending && !cpu.cpsr.i {
            pending = false;
            Executor::new(&mut cpu, bus).take_exception(ExceptionType::Irq);
            bus.write_word(0xfb02_0100, 0)
                .map_err(|error| error.to_string())?;
            bus.write_word(0xfb02_0200, 0)
                .map_err(|error| error.to_string())?;
        }
        let pc = cpu.regs[15];
        if pc == 0x4474_94f0 && cpu.cpsr.t {
            handlers += 1;
        }
        // The guest FS server sets its ready byte after all partition mounts.
        if pc == 0x44be_e988 && cpu.cpsr.t && handlers > 0 {
            mounted = true;
            eprintln!("SEMC mount returned at step {count}");
        }
        if mounted
            && count % 4096 == 0
            && bus
                .log()
                .split(|&b| b == b'\n')
                .any(|line| line == b"OS: core startup complete!")
        {
            eprintln!(
                "OSE core startup complete at step {count}, svc={calls} ticks={ticks} OSTICK entries={handlers}"
            );
            return Ok(());
        }
        if count % 4096 == 0
            && ticks > 0
            && bus
                .log()
                .windows(UNCONFIGURED.len())
                .any(|line| line == UNCONFIGURED)
        {
            return Err(format!(
                "unconfigured SEMC filesystem at step {count}, ticks={ticks} OSTICK entries={handlers}; supply a configured flash dump"
            ));
        }
        if count % 2_000_000 == 0 {
            eprintln!("step={count} pc={pc:#010x} svc={calls}");
        }
        if cpu.cpsr.j {
            return Err(format!("unexpected DBX entry at {pc:#010x}"));
        }
        let bytes = bus
            .read_word(pc)
            .map_err(|error| error.to_string())?
            .to_le_bytes();
        // ARMv5 executes the halves of Thumb BL/BLX independently.
        let (state, len) = if cpu.cpsr.t {
            (ExecutionState::Thumb, 2)
        } else {
            (ExecutionState::Aarch32, 4)
        };
        decoder.set_state(state);
        let instruction = decoder
            .decode_for_isa(&bytes[..len], Aarch32Isa::V5TEJ)
            .map_err(|error| format!("decode at {pc:#010x}: {error:?}"))?;
        let mut executor = Executor::new(&mut cpu, bus);
        match executor.execute(&instruction) {
            ExecResult::Continue => cpu.regs[15] = pc.wrapping_add(len as u32),
            ExecResult::Branch(target) => cpu.regs[15] = target,
            ExecResult::Exception(exception @ ExceptionType::SupervisorCall(_)) => {
                executor.take_exception(exception);
                calls += 1;
            }
            ExecResult::Halt => {
                if ticks == 0 {
                    eprintln!("wait at {pc:#010x} step={count} svc={calls}");
                }
                if matches!(pc, 0x44c2_3c1c | 0xb838)
                    && calls > 0
                    && (ticks > 0 || server_started(bus.log()))
                {
                    if !continue_boot {
                        return Ok(());
                    }
                    if pending {
                        return Err("masked IRQ still pending at WFI".into());
                    }
                    bus.tick().map_err(|error| error.to_string())?;
                    pending = true;
                    ticks += 1;
                    cpu.regs[15] = pc.wrapping_add(4);
                    continue;
                }
                return Err("wait before SEMC filesystem startup".into());
            }
            other => return Err(format!("stop at {pc:#010x} {other:?}")),
        }
    }
    Err(format!("budget exhausted at {:#010x}", cpu.regs[15]))
}

fn server_started(log: &[u8]) -> bool {
    let mut lines = log.split(|&byte| byte == b'\n');
    [
        "OS: core startup of System",
        "OS: MMU and data cache setup",
        "FS: Server processes started.",
    ]
    .iter()
    .all(|expected| lines.any(|line| line == expected.as_bytes()))
}

fn load_fs(bus: &mut Bus, dump: &[u8]) -> Result<(), String> {
    // Accept a complete 32 MiB flash dump or the two consecutive segments.
    let start = (FS_START - FLASH) as usize;
    let (first, second) = match dump.len() {
        0x2000000 => (&dump[start..0xf00000], &dump[0x1000000..]),
        0x1200000 => dump.split_at(0x200000),
        _ => return Err("expected 32 MiB flash or 18 MiB concatenated filesystem segments".into()),
    };
    bus.flash[start..0xf00000].copy_from_slice(first);
    bus.flash[0x1000000..].copy_from_slice(second);
    Ok(())
}

fn run() -> Result<(), String> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected K300i R2AE033 .raw path")?;
    let image = std::fs::read(path).map_err(|error| error.to_string())?;
    if format!("{:x}", Sha256::digest(&image)) != IMAGE_HASH {
        return Err(format!("expected R2AE033 raw SHA-256 {IMAGE_HASH}"));
    }
    eprintln!("K300i R2AE033 reset, ARMv5TEJ, limit {BUDGET} instructions");
    let mut bus = Bus::new(image);
    let mut args = std::env::args_os().skip(2);
    let continue_boot = match args.next() {
        None => false,
        Some(flag) if flag == "--synthetic-fs" => {
            if args.next().is_some() {
                return Err("--synthetic-fs takes no dump".into());
            }
            eprintln!("using synthetic empty SEMC root, no vendor content");
            volume::initialize(&mut bus.flash[(FS_START - FLASH) as usize..]);
            true
        }
        Some(flag) if flag == "--continue" => true,
        _ => return Err("expected --continue [flash-dump] or --synthetic-fs".into()),
    };
    if let Some(path) = args.next() {
        if args.next().is_some() {
            return Err("unexpected extra argument".into());
        }
        load_fs(
            &mut bus,
            &std::fs::read(path).map_err(|error| error.to_string())?,
        )?;
    }
    let result = boot(&mut bus, BUDGET, continue_boot);
    println!("{}", String::from_utf8_lossy(bus.log()));
    result
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Bus, FLASH, FS_END, FS_START, RAM, boot, load_fs, server_started};
    use rax::isa::arm::aarch32::cpu::ArmMemory;

    #[test]
    fn reset_vector_copy_is_writable_and_independent() {
        let mut bus = Bus::new(0xeaff_fffeu32.to_le_bytes().to_vec());
        assert_eq!(bus.read_word(0).unwrap(), 0xeaff_fffe);
        assert_eq!(
            boot(&mut bus, 10, false).unwrap_err(),
            "budget exhausted at 0x00000000"
        );
        bus.write_word(0, 0).unwrap();
        assert_eq!(bus.read_word(FLASH).unwrap(), 0xeaff_fffe);
        bus.write_word(RAM + 0x7f_fffc, 0xabcd_1234).unwrap();
        assert_eq!(bus.read_halfword(RAM + 0x7f_fffe).unwrap(), 0xabcd);
    }

    #[test]
    fn flash_probe_reports_one_32_mib_region_and_restores_array() {
        let mut bus = Bus::new(vec![0x42]);
        bus.write_halfword(FLASH + 0xaa, 0x98).unwrap();
        for (offset, byte) in b"QRY".iter().enumerate() {
            assert_eq!(
                bus.read_halfword(FLASH + 0x20 + 2 * offset as u32).unwrap(),
                u16::from(*byte)
            );
        }
        assert_eq!(bus.get(FLASH + 2 * 0x2c), 1);
        let field = |index: u32| {
            u32::from(bus.get(FLASH + 2 * index)) + (u32::from(bus.get(FLASH + 2 * index + 2)) << 8)
        };
        assert_eq!((field(0x2d) + 1) * field(0x2f) * 256, 32 << 20);
        bus.write_halfword(FLASH, 0x90).unwrap();
        assert_eq!(bus.read_halfword(FLASH).unwrap(), 0x89);
        assert_eq!(bus.read_halfword(FLASH + 0x20).unwrap(), u16::from(b'Q'));
        assert_eq!(1u32 << bus.get(FLASH + 0x54), 64);
        bus.write_halfword(FLASH, 0xff).unwrap();
        assert_eq!(bus.read_halfword(FLASH).unwrap(), 0xff42);
    }

    #[test]
    fn require_ordered_guest_log_evidence() {
        assert!(!server_started(b"FS: Server processes started."));
        assert!(!server_started(
            b"OS: core startup of System\nOS: Failed to add flash @ 0x44000000"
        ));
        assert!(server_started(b"OS: core startup of System\nOS: MMU and data cache setup\nFS: Server processes started."));
    }

    #[test]
    fn x16_program_clears_bits_and_erase_stops_at_block_boundary() {
        let mut bus = Bus::new(Vec::new());
        let last = FS_END - 2;
        for (address, data) in [(last, 0xf00f), (last, 0x0ff0), (last - 0x20000, 0x1234)] {
            bus.write_halfword(address, 0x40).unwrap();
            bus.write_halfword(address, data).unwrap();
            assert_eq!(bus.read_halfword(address).unwrap(), 0x80);
            bus.write_halfword(address, 0xff).unwrap();
        }
        assert_eq!(bus.read_halfword(last).unwrap(), 0);
        bus.write_halfword(last, 0x20).unwrap();
        bus.write_halfword(last, 0xd0).unwrap();
        bus.write_halfword(last, 0xff).unwrap();
        assert_eq!(bus.read_halfword(last).unwrap(), 0xffff);
        assert_eq!(bus.read_halfword(last - 0x20000).unwrap(), 0x1234);
        assert!(bus.write_halfword(FS_END - 1, 0x40).is_err());
    }

    #[test]
    fn import_only_filesystem_segments() {
        let mut bus = Bus::new(vec![42]);
        assert!(load_fs(&mut bus, &[1, 2]).is_err());
        for size in [0x1200000, 0x2000000] {
            let mut dump = vec![0; size];
            dump[size - 0x1000000] = 99;
            load_fs(&mut bus, &dump).unwrap();
            assert_eq!(bus.get(FLASH), 42);
            assert_eq!(bus.get(FS_START), 0);
            assert_eq!(bus.get(0x44ef_ffff), 0);
            assert_eq!(bus.get(0x44f0_0000), 255);
            assert_eq!(bus.get(0x44ff_ffff), 255);
            assert_eq!(bus.get(0x4500_0000), 99);
            assert_eq!(bus.get(FS_END - 1), 0);
        }
    }

    #[test]
    fn scheduler_wakeup_routes_source_and_wraps_counter() {
        let mut bus = Bus::new(Vec::new());
        bus.write_byte(0xf905_0000, 255).unwrap();
        bus.tick().unwrap();
        assert_eq!(bus.get(0xf905_0000), 0);
        assert_eq!(bus.read_word(0xfb02_0100).unwrap(), 1 << 28);
        assert_eq!(bus.read_word(0xfb02_0200).unwrap(), 1 << 25);
        assert_eq!(
            bus.read_word(0xfb02_0110).unwrap() + bus.read_word(0xfb02_0210).unwrap(),
            53
        );
    }

    #[test]
    fn buffered_write_commits_only_on_confirm() {
        let mut bus = Bus::new(Vec::new());
        let address = 0x44f0_0000;
        bus.write_halfword(address, 0xe8).unwrap();
        assert_eq!(bus.read_halfword(address).unwrap(), 0x80);
        bus.write_halfword(address, 1).unwrap();
        bus.write_halfword(address, 0xff07).unwrap();
        bus.write_halfword(address + 2, 0x00d0).unwrap();
        assert_eq!(bus.read_word(address).unwrap(), u32::MAX);
        bus.write_halfword(address, 0xd0).unwrap();
        bus.write_halfword(address, 0xff).unwrap();
        assert_eq!(bus.read_word(address).unwrap(), 0x00d0_ff07);
        let end = FS_END - 2;
        bus.write_halfword(end, 0xe8).unwrap();
        bus.write_halfword(end, 1).unwrap();
        assert_eq!(bus.read_halfword(end).unwrap(), 0xb0);
        bus.write_halfword(end, 0xff).unwrap();
        assert_eq!(bus.read_halfword(end).unwrap(), 0xffff);
    }
}
