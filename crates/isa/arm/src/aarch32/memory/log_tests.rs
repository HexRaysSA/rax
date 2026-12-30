//! The logged accesses of single instructions.

use std::cell::RefCell;

use rax_core::attempt::Flush;
use rax_core::guest::Aarch32Isa;
use rax_memory::log::{AccessLog, Contents, Part};
use rax_model_arm::decoder::Aarch32Decoder;

use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError};
use crate::aarch32::execute::instructions::{ExclusiveMonitor, ExecResult, Executor};

const SIZE: usize = 0x1000;
const DATA: u32 = 0x800;
/// Another process with the FCSE.
const PROCESS: u32 = 3 << 25;

/// Memory with a log and with its own monitor for exclusive accesses.
struct TestMemory {
    bytes: Vec<u8>,
    is_big_endian: bool,
    reserved: Option<u32>,
    /// That of the CPU, which has to agree.
    monitor: ExclusiveMonitor,
    log: AccessLog,
    /// Addresses of all successful accesses, without those of fetches.
    touched: RefCell<Vec<u32>>,
}

impl TestMemory {
    fn new(is_big_endian: bool) -> Self {
        let mut log = AccessLog::default();
        log.set(true);
        Self {
            bytes: (0..SIZE).map(|index| (index * 7 + 1) as u8).collect(),
            is_big_endian,
            reserved: None,
            monitor: ExclusiveMonitor::default(),
            log,
            touched: RefCell::default(),
        }
    }

    fn load<const N: usize>(&self, address: u32) -> Result<[u8; N], MemoryError> {
        let start = address as usize;
        let bytes = self.bytes.get(start..start + N);
        let mut bytes: [u8; N] = bytes
            .ok_or(MemoryError::OutOfBounds(address))?
            .try_into()
            .unwrap();
        self.touched.borrow_mut().push(address);
        if self.is_big_endian {
            bytes.reverse();
        }
        Ok(bytes)
    }

    fn store<const N: usize>(&mut self, address: u32, value: [u8; N]) -> Result<(), MemoryError> {
        let start = address as usize;
        let bytes = self.bytes.get_mut(start..start + N);
        bytes
            .ok_or(MemoryError::OutOfBounds(address))?
            .copy_from_slice(&value);
        if self.is_big_endian {
            self.bytes[start..start + N].reverse();
        }
        self.touched.borrow_mut().push(address);
        Ok(())
    }

    /// The logged accesses: whether they write, their addresses and bytes.
    fn accesses(&mut self) -> Vec<(bool, u32, Vec<u8>)> {
        let accesses = self.log.accesses(Part::Instruction).map(|access| {
            let Contents::Word { size, value } = access.contents else {
                unreachable!("no access has more than eight bytes");
            };
            let bytes = value.to_le_bytes()[..usize::from(size)].to_vec();
            (access.is_write, access.address as u32, bytes)
        });
        accesses.collect()
    }
}

impl ArmMemory for TestMemory {
    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        self.load(addr).map(u32::from_le_bytes)
    }
    fn write_word(&mut self, addr: u32, value: u32) -> Result<(), MemoryError> {
        self.store(addr, value.to_le_bytes())
    }
    fn write_jazelle_words(&mut self, words: &[(u32, u32)]) -> Result<(), (u32, MemoryError)> {
        for &(addr, value) in words {
            self.write_word(addr, value)
                .map_err(|error| (addr, error))?;
        }
        Ok(())
    }
    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        self.load(addr).map(u16::from_le_bytes)
    }
    fn write_halfword(&mut self, addr: u32, value: u16) -> Result<(), MemoryError> {
        self.store(addr, value.to_le_bytes())
    }
    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        self.load(addr).map(u8::from_le_bytes)
    }
    fn fetch_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        Ok(self.bytes[addr as usize])
    }
    fn write_byte(&mut self, addr: u32, value: u8) -> Result<(), MemoryError> {
        self.store(addr, [value])
    }

    fn load_exclusive(&mut self, addr: u32, size: u8) -> Option<Result<u64, MemoryError>> {
        self.reserved = Some(addr);
        Some(match size {
            1 => self.read_byte(addr).map(u64::from),
            2 => self.read_halfword(addr).map(u64::from),
            4 => self.read_word(addr).map(u64::from),
            _ => self.read_word(addr).and_then(|first| {
                let second = self.read_word(addr + 4)?;
                Ok(u64::from(first) | u64::from(second) << 32)
            }),
        })
    }

    fn store_exclusive(
        &mut self,
        addr: u32,
        size: u8,
        value: u64,
    ) -> Option<Result<bool, MemoryError>> {
        if self.reserved.take() != Some(addr) {
            return Some(Ok(false));
        }
        let result = match size {
            1 => self.write_byte(addr, value as u8),
            2 => self.write_halfword(addr, value as u16),
            4 => self.write_word(addr, value as u32),
            _ => self
                .write_word(addr, value as u32)
                .and_then(|()| self.write_word(addr + 4, (value >> 32) as u32)),
        };
        Some(result.map(|()| true))
    }

    fn access_log(&self) -> Option<&AccessLog> {
        Some(&self.log)
    }
    fn is_big_endian(&self) -> bool {
        self.is_big_endian
    }
}

/// A CPU whose registers R0 and SP have the address `base`.
fn cpu(isa: Aarch32Isa, base: u32) -> Armv7Cpu {
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(isa);
    cpu.vfp.fpexc = 0x4000_0000;
    cpu.regs[..13].copy_from_slice(&std::array::from_fn::<u32, 13, _>(|index| {
        0x0302_0100_u32.wrapping_mul(index as u32 + 1)
    }));
    cpu.regs[0] = base;
    cpu.regs[13] = base;
    for (index, register) in cpu.vfp.dregs.iter_mut().enumerate() {
        *register = 0x8877_6655_4433_2211_u64.wrapping_mul(index as u64 + 1);
    }
    cpu
}

fn execute(cpu: &mut Armv7Cpu, memory: &mut TestMemory, raw: u32) -> ExecResult {
    let insn = Aarch32Decoder::decode(raw).unwrap();
    memory.log.clear();
    memory.touched.borrow_mut().clear();
    let monitor = std::mem::take(&mut memory.monitor);
    let mut executor = Executor::new(cpu, memory);
    executor.exclusive_monitor = monitor;
    let result = executor.execute(&insn);
    memory.monitor = executor.exclusive_monitor;
    result
}

/// Runs an instruction and checks that the log explains it: the loaded bytes were
/// in the memory, the stored bytes are what has changed, and there is an entry
/// for each access. Returns whether each access writes, its address and size.
fn check(
    cpu: &mut Armv7Cpu,
    memory: &mut TestMemory,
    raw: u32,
) -> (ExecResult, Vec<(bool, u32, usize)>) {
    let mut expected = memory.bytes.clone();
    let result = execute(cpu, memory, raw);
    let mut shape = Vec::new();
    for (is_write, address, bytes) in memory.accesses() {
        let place = &mut expected[address as usize..][..bytes.len()];
        match is_write {
            true => place.copy_from_slice(&bytes),
            false => assert_eq!(*place, bytes, "{raw:#x}"),
        }
        shape.push((is_write, address, bytes.len()));
    }
    assert_eq!(memory.bytes, expected, "{raw:#x}");
    // Those of a pair touch two words.
    let logged = shape.iter().flat_map(|(_, address, size)| {
        let second = (*size == 8).then_some(address + 4);
        std::iter::once(*address).chain(second)
    });
    assert_eq!(logged.collect::<Vec<_>>(), *memory.touched.borrow());
    (result, shape)
}

const LOAD: bool = false;
const STORE: bool = true;

#[test]
fn the_log_has_each_access_of_an_instruction() {
    let at = |offset: u32| DATA + offset;
    let cases: [(u32, Vec<(bool, u32, usize)>); 22] = [
        // ldr r1, [r0]
        (0xe590_1000, vec![(LOAD, DATA, 4)]),
        // ldrb r1, [r0, #1]
        (0xe5d0_1001, vec![(LOAD, at(1), 1)]),
        // ldrh r1, [r0, #2]
        (0xe1d0_10b2, vec![(LOAD, at(2), 2)]),
        // ldrsb r1, [r0, #1]
        (0xe1d0_10d1, vec![(LOAD, at(1), 1)]),
        // ldrd r2, r3, [r0]
        (0xe1c0_20d0, vec![(LOAD, DATA, 4), (LOAD, at(4), 4)]),
        // ldm r0, {r1, r2}
        (0xe890_0006, vec![(LOAD, DATA, 4), (LOAD, at(4), 4)]),
        // stm r0!, {r1, r2, r3}
        (
            0xe8a0_000e,
            vec![(STORE, DATA, 4), (STORE, at(4), 4), (STORE, at(8), 4)],
        ),
        // str r1, [r0]
        (0xe580_1000, vec![(STORE, DATA, 4)]),
        // strb r1, [r0]
        (0xe5c0_1000, vec![(STORE, DATA, 1)]),
        // strh r1, [r0]
        (0xe1c0_10b0, vec![(STORE, DATA, 2)]),
        // strd r2, r3, [r0]
        (0xe1c0_20f0, vec![(STORE, DATA, 4), (STORE, at(4), 4)]),
        // push {r1, r2}
        (
            0xe92d_0006,
            vec![(STORE, DATA - 8, 4), (STORE, DATA - 4, 4)],
        ),
        // ldrex r1, [r0]
        (0xe190_1f9f, vec![(LOAD, DATA, 4)]),
        // strex r4, r1, [r0], which succeeds after that load
        (0xe180_4f91, vec![(STORE, DATA, 4)]),
        // strex r4, r1, [r0], which does not succeed again
        (0xe180_4f91, vec![]),
        // ldrexd r2, r3, [r0]
        (0xe1b0_2f9f, vec![(LOAD, DATA, 8)]),
        // strexd r4, r2, r3, [r0]
        (0xe1a0_4f92, vec![(STORE, DATA, 8)]),
        // vldr d0, [r0]
        (0xed90_0b00, vec![(LOAD, DATA, 4), (LOAD, at(4), 4)]),
        // vstr d1, [r0]
        (0xed80_1b00, vec![(STORE, DATA, 4), (STORE, at(4), 4)]),
        // vldm r0, {d0}
        (0xec90_0b02, vec![(LOAD, DATA, 4), (LOAD, at(4), 4)]),
        // pld [r0]
        (0xf5d0_f000, vec![]),
        // mov r1, r0
        (0xe1a0_1000, vec![]),
    ];
    for is_big_endian in [false, true] {
        let mut memory = TestMemory::new(is_big_endian);
        for (raw, expected) in &cases {
            // The word order of a pair of core registers in a double register
            // depends on the state of the CPU.
            let mut cpu = cpu(Aarch32Isa::V7A, DATA);
            cpu.cpsr.e = is_big_endian;
            let (result, shape) = check(&mut cpu, &mut memory, *raw);
            assert!(matches!(result, ExecResult::Continue), "{raw:#x}");
            assert_eq!(shape, *expected, "{raw:#x}");
        }
    }
}

#[test]
fn vector_and_unaligned_accesses_are_complete() {
    for is_big_endian in [false, true] {
        for raw in [
            // vld1.8 {d0}, [r0] and vst1.8 {d1}, [r0]
            0xf420_070f_u32,
            0xf400_170f,
            // vld4.16 {d0, d1, d2, d3}, [r0] and vst2.32 {d4, d5}, [r0]
            0xf420_004f,
            0xf400_488f,
            // ldr r1, [r0, #1] and str r1, [r0, #3]
            0xe590_1001,
            0xe580_1003,
        ] {
            let mut memory = TestMemory::new(is_big_endian);
            let mut cpu = cpu(Aarch32Isa::V7A, DATA);
            cpu.cpsr.e = is_big_endian;
            let (result, shape) = check(&mut cpu, &mut memory, raw);
            assert!(matches!(result, ExecResult::Continue), "{raw:#x}");
            let size: usize = shape.iter().map(|(.., size)| size).sum();
            let expected = match raw {
                0xf420_004f => 32,
                0xf400_488f => 16,
                0xe590_1001 | 0xe580_1003 => 4,
                _ => 8,
            };
            assert_eq!(size, expected, "{raw:#x}");
            assert!(shape.iter().all(|(is_write, ..)| *is_write == shape[0].0));
        }
    }
}

#[test]
fn a_swap_loads_and_stores() {
    for is_big_endian in [false, true] {
        // swp r2, r1, [r0] and swpb r2, r1, [r0]
        for (raw, size) in [(0xe100_2091, 4), (0xe140_2091, 1)] {
            let mut memory = TestMemory::new(is_big_endian);
            let mut cpu = cpu(Aarch32Isa::V5TEJ, DATA);
            let (_, shape) = check(&mut cpu, &mut memory, raw);
            assert_eq!(shape, [(LOAD, DATA, size), (STORE, DATA, size)]);
        }
    }
}

/// The accesses in front of a fault have happened.
#[test]
fn a_fault_has_no_entry() {
    let end = SIZE as u32;
    let mut memory = TestMemory::new(false);
    // stm r0, {r1, r2}, whose second word is not there
    let mut last = cpu(Aarch32Isa::V7A, end - 4);
    let (result, shape) = check(&mut last, &mut memory, 0xe880_0006);
    assert!(!matches!(result, ExecResult::Continue));
    assert_eq!(shape, [(STORE, end - 4, 4)]);
    for raw in [0xe590_1000, 0xe580_1000, 0xe190_1f9f, 0xe100_2091] {
        let mut outside = cpu(Aarch32Isa::V7A, end);
        let (result, shape) = check(&mut outside, &mut memory, raw);
        assert!(!matches!(result, ExecResult::Continue), "{raw:#x}");
        assert!(shape.is_empty(), "{raw:#x}");
    }
}

#[test]
fn nothing_is_logged_while_the_log_is_off() {
    let mut memory = TestMemory::new(false);
    memory.log.set(false);
    let mut cpu = cpu(Aarch32Isa::V7A, DATA);
    for raw in [0xe590_1000, 0xe580_1000, 0xe190_1f9f, 0xee08_0f17] {
        execute(&mut cpu, &mut memory, raw);
        assert!(memory.log.is_empty() && memory.log.flushes().is_empty());
    }
}

#[test]
fn writes_to_cp15_end_translations() {
    // The register that the instructions write.
    let value = 0x0123_4567;
    let page = Flush::Page(0x0123_4000);
    for (raw, process, flushes) in [
        // TLBIALL, TLBIMVA and TLBIASID: mcr p15, 0, r0, c8, c7, #op
        (0xee08_0f17, 0, vec![Flush::All]),
        (0xee08_0f37, 0, vec![page]),
        // The operand is an address behind the FCSE.
        (0xee08_0f37, PROCESS, vec![Flush::All]),
        (0xee08_0f57, 0, vec![Flush::Private]),
        // FCSEIDR and TTBCR
        (0xee0d_0f10, 0, vec![Flush::All]),
        (0xee02_0f50, 0, vec![Flush::All]),
        // TTBR0 and CONTEXTIDR select other tables, which the owner sees.
        (0xee02_0f10, 0, vec![]),
        (0xee0d_0f30, 0, vec![]),
        // A data memory barrier
        (0xee07_0fba, 0, vec![]),
    ] {
        let mut memory = TestMemory::new(false);
        let mut cpu = cpu(Aarch32Isa::V6K, value);
        cpu.cp15.fcseidr = process;
        let result = execute(&mut cpu, &mut memory, raw);
        assert!(matches!(result, ExecResult::Continue), "{raw:#x}");
        assert_eq!(memory.log.flushes(), flushes, "{raw:#x}");
        assert!(memory.log.is_empty());
    }
}
