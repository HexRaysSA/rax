//! Bounded, direct-interpreter boot of the K300i R2AE033 main firmware.
//! Uses the guest's own OSE log, SVC vector and filesystem server as witnesses.
//! This is an identity-mapped startup model. It does not enforce MMU permissions.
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

#[derive(Default)]
enum FlashMode {
    #[default]
    Array,
    Query,
    Id,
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
        0x2a => 5,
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
                if offset < 512 {
                    match self.mode {
                        FlashMode::Query => {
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
                        FlashMode::Array => {}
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
                // Only the low command byte affects this read-only flash model.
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

    fn log(&self) -> &[u8] {
        let buffer = &self.ram[0x60e04..0x61e04];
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

fn boot(bus: &mut Bus, budget: u32) -> Result<(), String> {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    let mut decoder = Decoder::new(ExecutionState::Aarch32);
    let mut calls = 0;
    for count in 1..=budget {
        let pc = cpu.regs[15];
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
                eprintln!("wait at {pc:#010x} step={count} svc={calls}");
                if pc == 0x44c2_3c1c && calls > 0 && server_started(bus.log()) {
                    return Ok(());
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
    let result = boot(&mut bus, BUDGET);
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
    use super::{Bus, FLASH, RAM, boot, server_started};
    use rax::isa::arm::aarch32::cpu::ArmMemory;

    #[test]
    fn reset_vector_copy_is_writable_and_independent() {
        let mut bus = Bus::new(0xeaff_fffeu32.to_le_bytes().to_vec());
        assert_eq!(bus.read_word(0).unwrap(), 0xeaff_fffe);
        assert_eq!(
            boot(&mut bus, 10).unwrap_err(),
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
}
