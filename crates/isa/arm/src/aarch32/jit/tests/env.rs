//! A CPU with paged RAM for comparing native code with the interpreter.

use super::differential::Random;
use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError, ProcessorMode, Psr};
use crate::aarch32::execute::instructions::{
    ExceptionType, ExclusiveMonitor, ExecResult, Executor, thumb_restores_cpsr,
};
use crate::aarch32::jit::rehearsal::RehearsedState;
use crate::aarch32::jit::system::{NoTransfer, Outcome};
use crate::aarch32::jit::{
    CodeChanges, DataUse, PAGE_SIZE, RegionEnv, RegionJit, RunExit, SingleAccess, StaleAddresses,
    Step, TranslationScope, system,
};
use rax_core::guest::Aarch32Isa;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic, ThumbDecoder};
use std::cell::RefCell;
use std::collections::BTreeSet;

/// Address of the first RAM byte, unless [`TestEnv::move_ram`] changes it. The
/// page below it is unmapped.
pub(super) const RAM_BASE: u32 = 0x0001_0000;
pub(super) const RAM_PAGES: u32 = 8;
pub(super) const RAM_SIZE: u32 = RAM_PAGES * PAGE_SIZE as u32;
/// Where test code goes.
pub(super) const CODE: u32 = RAM_BASE;
/// The last page can be read but not written.
pub(super) const READ_ONLY: u32 = RAM_BASE + READ_ONLY_OFFSET as u32;
const READ_ONLY_OFFSET: usize = RAM_SIZE as usize - PAGE_SIZE;

/// The first of the [`Device`]'s registers, each of which is a word.
pub(super) const DEVICE: u32 = 0x4000_0000;
const DEVICE_SIZE: u32 = 0x1000;
/// A store here sets the two interrupt lines to those bits of its value.
pub(super) const DEVICE_LINES: u32 = DEVICE + 0x20;
const IRQ_LINE: u32 = 1 << 7;
const FIQ_LINE: u32 = 1 << 6;
/// A store here has the device write [`TRANSFERRED`] to the RAM at its value.
pub(super) const DEVICE_TRANSFER: u32 = DEVICE + 0x24;
/// An instruction: add r4, r4, #16.
pub(super) const TRANSFERRED: u32 = 0xe284_4010;
/// A store here exchanges the host memory of two pages, whose numbers are in the lowest
/// bits of its value, as another CPU does with the translation tables. Nothing happens
/// if one of them is the page with the code. Bit 6 of the value selects
/// [`StaleAddresses::Translations`].
pub(super) const DEVICE_EXCHANGE: u32 = DEVICE + 0x28;

/// The event of an instruction that the core does not have.
const UNDEFINED: &str = "Undefined";

/// A page of registers. Each load gives another value.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Device {
    /// The time in instructions, the address, the size in bytes and the value
    /// of each access. A load has the opposite sign of the size.
    pub(super) accesses: RefCell<Vec<(u64, u32, i32, u32)>>,
}

#[derive(Clone)]
pub(super) struct TestMemory {
    pub(super) device: Device,
    /// The number of the current instruction, which is what the device has for
    /// a time.
    time: u64,
    /// The interrupt lines that the device has set in this instruction.
    lines: Option<u32>,
    /// Address of the first byte. RAM can go on at address zero.
    base: u32,
    /// The page of `bytes` that has the data of each page from `base` on. `None`
    /// stands for a page without memory, like all pages behind the last one here.
    frames: Vec<Option<usize>>,
    /// The answer to the next [`RegionEnv::begin_access`].
    stale: StaleAddresses,
    pub(super) bytes: Vec<u8>,
    /// Ranges stored to pages with compiled code.
    changed_code: Vec<(u64, u64)>,
    code_pages: BTreeSet<u64>,
    fixup: bool,
    /// The order of the bytes of the next instruction's data.
    big_endian: bool,
    /// Pages that LDRT, STRT and their relatives cannot access. Nothing else
    /// is refused there, so programs in User mode do not have such pages.
    pub(super) privileged_pages: BTreeSet<u32>,
    /// Whether the accesses have the permissions of User mode.
    as_user: bool,
}

impl TestMemory {
    pub(super) fn word_at(&self, address: u32) -> u32 {
        self.read(address)
            .map(u32::from_le_bytes)
            .expect("an address in RAM")
    }

    /// A halfword of code.
    pub(super) fn halfword_at(&self, address: u32) -> Option<u16> {
        self.read(address).map(u16::from_le_bytes).ok()
    }

    pub(super) fn write_word_at(&mut self, address: u32, value: u32) {
        self.write(address, &value.to_le_bytes())
            .expect("an address in writable RAM");
    }

    fn read<const N: usize>(&self, address: u32) -> Result<[u8; N], MemoryError> {
        let mut result = [0; N];
        for (index, byte) in result.iter_mut().enumerate() {
            let address = address.wrapping_add(index as u32);
            let offset = self.offset(address);
            let offset = offset.ok_or(MemoryError::OutOfBounds(address))?;
            *byte = self.bytes[offset];
        }
        Ok(result)
    }

    /// Whether data accesses with `usage` can reach the page at `page`.
    fn permits(&self, page: u32, usage: DataUse) -> bool {
        !usage.as_user || !self.privileged_pages.contains(&page)
    }

    /// Checks the permissions of a data access to `size` bytes.
    fn check_user(&self, address: u32, size: u32) -> Result<(), MemoryError> {
        let usage = DataUse {
            is_store: false,
            as_user: self.as_user,
        };
        let refused = (0..size)
            .map(|index| address.wrapping_add(index))
            .find(|address| !self.permits(address & !(PAGE_SIZE as u32 - 1), usage));
        refused.map_or(Ok(()), |address| {
            Err(MemoryError::PermissionDenied(address))
        })
    }

    /// Reads for a data access of the CPU, which a device can see.
    fn load<const N: usize>(&self, address: u32) -> Result<[u8; N], MemoryError> {
        self.check_user(address, N as u32)?;
        if address.wrapping_sub(DEVICE) >= DEVICE_SIZE {
            return self.read(address);
        }
        let mut accesses = self.device.accesses.borrow_mut();
        let count = accesses.len() as u32 + 1;
        let value = (count ^ address).wrapping_mul(0x9e37_79b9);
        accesses.push((self.time, address, -(N as i32), value));
        Ok(std::array::from_fn(|index| value.to_le_bytes()[index]))
    }

    /// Writes for a data access of the CPU.
    fn store(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryError> {
        self.check_user(address, data.len() as u32)?;
        if address.wrapping_sub(DEVICE) >= DEVICE_SIZE {
            return self.write(address, data);
        }
        let mut bytes = [0; 4];
        bytes[..data.len()].copy_from_slice(data);
        let value = u32::from_le_bytes(bytes);
        let access = (self.time, address, data.len() as i32, value);
        self.device.accesses.get_mut().push(access);
        match address {
            DEVICE_LINES => self.lines = Some(value & (IRQ_LINE | FIQ_LINE)),
            DEVICE_TRANSFER => self.write(value, &TRANSFERRED.to_le_bytes())?,
            DEVICE_EXCHANGE => {
                let [first, second] = [0, 3].map(|bit| (value >> bit) as usize % self.frames.len());
                if first != 0 && second != 0 {
                    self.exchange_pages(first, second);
                    if value >> 6 & 1 != 0 {
                        self.stale = StaleAddresses::Translations;
                    } else if self.stale != StaleAddresses::Translations {
                        self.stale = StaleAddresses::All;
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Exchanges the host memory of two pages, which are counted from `base`. A page
    /// keeps the identity of its code, so its code changes.
    fn exchange_pages(&mut self, first: usize, second: usize) {
        self.frames.swap(first, second);
        for page in [first, second] {
            let page = u64::from(self.base) + (page * PAGE_SIZE) as u64;
            if self.code_pages.contains(&page) {
                self.changed_code.push((page, PAGE_SIZE as u64));
            }
        }
    }

    /// The position of a byte in `bytes`.
    fn offset(&self, address: u32) -> Option<usize> {
        let offset = address.wrapping_sub(self.base) as usize;
        let frame = self.frames.get(offset / PAGE_SIZE)?;
        frame.map(|frame| frame * PAGE_SIZE + offset % PAGE_SIZE)
    }

    fn write(&mut self, address: u32, data: &[u8]) -> Result<(), MemoryError> {
        for index in 0..data.len() as u32 {
            let address = address.wrapping_add(index);
            match self.offset(address) {
                None => return Err(MemoryError::OutOfBounds(address)),
                Some(READ_ONLY_OFFSET..) => {
                    return Err(MemoryError::PermissionDenied(address));
                }
                Some(_) => {}
            }
        }
        for (index, &byte) in data.iter().enumerate() {
            let address = address.wrapping_add(index as u32);
            let offset = self.offset(address).expect("an address in RAM");
            self.bytes[offset] = byte;
            let page = u64::from(address) & !(PAGE_SIZE as u64 - 1);
            if self.code_pages.contains(&page) {
                self.changed_code.push((u64::from(address), 1));
            }
        }
        Ok(())
    }
}

impl ArmMemory for TestMemory {
    fn read_word(&self, address: u32) -> Result<u32, MemoryError> {
        let bytes = self.load(address)?;
        Ok(if self.big_endian {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        })
    }

    fn write_word(&mut self, address: u32, value: u32) -> Result<(), MemoryError> {
        let bytes = if self.big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.store(address, &bytes)
    }

    fn read_halfword(&self, address: u32) -> Result<u16, MemoryError> {
        let bytes = self.load(address)?;
        Ok(if self.big_endian {
            u16::from_be_bytes(bytes)
        } else {
            u16::from_le_bytes(bytes)
        })
    }

    fn write_halfword(&mut self, address: u32, value: u16) -> Result<(), MemoryError> {
        let bytes = if self.big_endian {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.store(address, &bytes)
    }

    fn read_byte(&self, address: u32) -> Result<u8, MemoryError> {
        self.load(address).map(|[byte]| byte)
    }

    fn write_byte(&mut self, address: u32, value: u8) -> Result<(), MemoryError> {
        self.store(address, &[value])
    }

    fn set_user_access(&mut self, user: bool) {
        self.as_user = user;
    }

    fn linux_user_unaligned_fixup(&self) -> bool {
        self.fixup
    }
}

/// A CPU, its memory and the event that ended the last run.
#[derive(Clone)]
pub(super) struct TestEnv {
    pub(super) cpu: Armv7Cpu,
    pub(super) memory: TestMemory,
    pub(super) monitor: ExclusiveMonitor,
    pub(super) event: Option<String>,
    /// Instructions completed or attempted, in either way.
    pub(super) executed: u64,
    pub(super) hook: Option<u32>,
    /// Whether native code has to expect other CPUs in the memory.
    pub(super) shared: bool,
    /// Whether [`RegionEnv::store_if_unchanged`] stores, instead of leaving
    /// the store to the interpreter.
    pub(super) exchanges: bool,
    /// The interrupts that are asserted, in the positions of CPSR.I and
    /// CPSR.F. The instruction that unmasks one ends the run.
    pub(super) interrupts: u32,
    /// [`RegionEnv::loads_code`] of all pages.
    pub(super) loads_code: bool,
    /// Whether SVC, HVC, BKPT, undefined instructions and data accesses that
    /// fault enter their exceptions, instead of ending the run.
    pub(super) takes_exceptions: bool,
    /// Whether each page has a descriptor of its own.
    pub(super) has_small_pages: bool,
}

impl TestEnv {
    pub(super) fn new(isa: Aarch32Isa) -> Self {
        Self::with_profile(Aarch32CoreProfile::for_isa(isa))
    }

    pub(super) fn with_profile(profile: Aarch32CoreProfile) -> Self {
        let mut cpu = Armv7Cpu::new();
        cpu.configure_core_profile(profile);
        cpu.change_mode(ProcessorMode::User);
        cpu.cpsr = Psr::from_u32(ProcessorMode::User as u32);
        cpu.cp15.sctlr.set_a(false);
        cpu.cp15.cpacr.enable_vfp();
        if profile.has_vfp() {
            cpu.vfp.fpexc = 1 << 30;
        }
        cpu.regs[15] = CODE;
        TestEnv {
            cpu,
            memory: TestMemory {
                device: Device::default(),
                time: 0,
                lines: None,
                base: RAM_BASE,
                frames: (0..RAM_PAGES as usize).map(Some).collect(),
                stale: StaleAddresses::None,
                bytes: vec![0; RAM_SIZE as usize],
                changed_code: Vec::new(),
                code_pages: BTreeSet::new(),
                fixup: false,
                big_endian: false,
                privileged_pages: BTreeSet::new(),
                as_user: false,
            },
            monitor: ExclusiveMonitor::new(),
            event: None,
            executed: 0,
            hook: None,
            shared: false,
            exchanges: false,
            interrupts: 0,
            loads_code: true,
            takes_exceptions: false,
            has_small_pages: false,
        }
    }

    /// Puts the first RAM byte and the PC at `base`.
    pub(super) fn move_ram(&mut self, base: u32) {
        self.memory.base = base;
        self.cpu.regs[15] = base;
    }

    /// Gives the pages between the first and the last one their host memory in an
    /// arbitrary order. Their data changes with it.
    pub(super) fn scatter_pages(&mut self, random: &mut Random) {
        let frames = &mut self.memory.frames[1..RAM_PAGES as usize - 1];
        for last in (1..frames.len()).rev() {
            let other = random.below(last as u32 + 1) as usize;
            frames.swap(last, other);
        }
    }

    /// Exchanges the host memory of two pages, which are counted from the first one.
    pub(super) fn exchange_pages(&mut self, first: usize, second: usize) {
        self.memory.exchange_pages(first, second);
    }

    /// Adds a page that can only be read. It has the same distance to its host memory
    /// as the RAM had before any change of the order.
    pub(super) fn add_page(&mut self, page: usize) {
        let memory = &mut self.memory;
        memory.frames.resize(page + 1, None);
        memory.frames[page] = Some(page);
        memory.bytes.resize((page + 1) * PAGE_SIZE, 0);
    }

    /// Changes the mode and masks no interrupt.
    pub(super) fn set_mode(&mut self, mode: ProcessorMode) {
        self.cpu.change_mode(mode);
        self.cpu.cpsr.mode = mode as u8;
        self.cpu.cpsr.a = false;
        self.cpu.cpsr.i = false;
        self.cpu.cpsr.f = false;
    }

    /// Adds the optional Advanced SIMD instructions of ARMv8, which the
    /// profiles leave out.
    pub(super) fn enable_extensions(&mut self) {
        // VCMA, RDM, CRC32, SHA2, SHA1, and AES with VMULL.P64.
        const ISAR5: u32 = 0x1101_1120;
        // I8MM, BF16, FHM, DP and JSCVT.
        const ISAR6: u32 = 0x0110_0111;
        self.cpu.cp15.id_isar[5] |= ISAR5;
        self.cpu.cp15.id_isar6 |= ISAR6;
    }

    pub(super) fn set_fixup(&mut self, fixup: bool) {
        self.memory.fixup = fixup;
    }

    /// Stores code words or halfwords without recording a change.
    pub(super) fn load(&mut self, address: u32, bytes: &[u8]) {
        for (address, &byte) in (address..).zip(bytes) {
            let offset = self.memory.offset(address).expect("an address in RAM");
            self.memory.bytes[offset] = byte;
        }
    }

    /// Replaces code as a store of the CPU or of a device does.
    pub(super) fn store_code(&mut self, address: u32, bytes: &[u8]) {
        self.memory
            .write(address, bytes)
            .expect("an address in writable RAM");
    }

    pub(super) fn load_words(&mut self, address: u32, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.load(address, &bytes);
    }

    pub(super) fn load_halfwords(&mut self, address: u32, halfwords: &[u16]) {
        let bytes: Vec<u8> = halfwords
            .iter()
            .flat_map(|halfword| halfword.to_le_bytes())
            .collect();
        self.load(address, &bytes);
    }

    /// The state that native code and the interpreter must agree on.
    pub(super) fn observe(&self) -> Observed {
        Observed {
            state: RehearsedState::new(&self.cpu, Vec::new()),
            event: self.event.clone(),
            executed: self.executed,
            banked_registers: banked_registers(&self.cpu),
            saved_status: saved_status(&self.cpu),
            // The size of a closed monitor has no meaning. In shared memory
            // an exclusive load that ran natively opens no monitor.
            monitor: self
                .monitor
                .address
                .filter(|_| !self.shared)
                .map(|address| (address, self.monitor.size)),
            device: self.memory.device.clone(),
        }
    }

    fn fetch(&self) -> Result<(DecodedInsn, u32), String> {
        let pc = self.cpu.regs[15];
        let profile = self.cpu.core_profile();
        let mut bytes = [0; 4];
        let first: [u8; 2] = self
            .memory
            .read(pc)
            .map_err(|error| format!("fetch {error}"))?;
        bytes[..2].copy_from_slice(&first);
        let thumb = self.cpu.cpsr.t;
        let wide = !thumb
            || profile.has_thumb2()
                && ThumbDecoder::is_32bit_instruction(u16::from_le_bytes(first));
        if wide {
            let second: [u8; 2] = self
                .memory
                .read(pc.wrapping_add(2))
                .map_err(|error| format!("fetch {error}"))?;
            bytes[2..].copy_from_slice(&second);
        }
        let size = if wide { 4 } else { 2 };
        let decoder = if thumb {
            Decoder::new_thumb()
        } else {
            Decoder::new_arm()
        };
        decoder
            .decode_for_isa(&bytes[..size], profile.isa)
            .map(|insn| (insn, size as u32))
            .map_err(|error| format!("decode {error:?}"))
    }

    fn execute(&mut self) -> Option<String> {
        let pc = self.cpu.regs[15];
        if !self.cpu.cpsr.t && pc & 3 != 0 {
            return Some(format!("PC alignment {pc:#x}"));
        }
        if self.cpu.cpsr.j {
            return Some("Jazelle".into());
        }
        let (insn, size) = match self.fetch() {
            Ok(fetched) => fetched,
            Err(event) if event.starts_with("decode") && self.takes_exceptions => {
                self.take_exception(ExceptionType::UndefinedInstruction);
                return None;
            }
            Err(event) => return Some(event),
        };
        let registers = (self.cpu.regs, self.cpu.cpsr.clone());
        let in_it = self.cpu.cpsr.t && self.cpu.cpsr.in_it_block();
        self.memory.big_endian = self.cpu.cpsr.e;
        let mut executor = Executor::new(&mut self.cpu, &mut self.memory);
        executor.exclusive_monitor = std::mem::take(&mut self.monitor);
        let result = executor.execute(&insn);
        self.monitor = std::mem::take(&mut executor.exclusive_monitor);
        // An exception return whose condition fails does not branch.
        let restores_it = matches!(result, ExecResult::Branch(_)) && thumb_restores_cpsr(&insn);
        match result {
            ExecResult::Continue => self.cpu.regs[15] = pc.wrapping_add(size),
            // The CPSR from the stack decides about the alignment.
            ExecResult::Branch(target) if insn.mnemonic == Mnemonic::RFE => {
                self.cpu.regs[15] = target & !1;
            }
            ExecResult::Branch(target) => self.cpu.regs[15] = target,
            ExecResult::Exception(
                exception @ (ExceptionType::SupervisorCall(_)
                | ExceptionType::HypervisorCall(_)
                | ExceptionType::Breakpoint(_)),
            ) if self.takes_exceptions => {
                self.take_exception(exception);
                return None;
            }
            ExecResult::Undefined | ExecResult::Exception(ExceptionType::UndefinedInstruction)
                if self.takes_exceptions =>
            {
                (self.cpu.regs, self.cpu.cpsr) = registers;
                self.take_exception(ExceptionType::UndefinedInstruction);
                return None;
            }
            ExecResult::Undefined | ExecResult::Exception(ExceptionType::UndefinedInstruction) => {
                return Some(UNDEFINED.into());
            }
            ExecResult::MemoryFault(error) => {
                if self.takes_exceptions {
                    (self.cpu.regs, self.cpu.cpsr) = registers;
                }
                return self.fault(error);
            }
            other => return Some(format!("{other:?}")),
        }
        if in_it && !restores_it {
            self.cpu.cpsr.advance_it_state();
        }
        None
    }

    /// Takes the exception for a data access that failed with `error`, or
    /// returns the event that ends the run.
    fn fault(&mut self, error: MemoryError) -> Option<String> {
        if !self.takes_exceptions {
            return Some(format!("{:?}", ExecResult::MemoryFault(error)));
        }
        let (MemoryError::Unaligned(address)
        | MemoryError::OutOfBounds(address)
        | MemoryError::PermissionDenied(address)
        | MemoryError::BusError(address)) = error;
        self.cpu.cp15.dfar = address;
        self.take_exception(ExceptionType::DataAbort(address));
        None
    }

    /// Begins a step that executes the instruction at the PC, whose decoding is
    /// `insn`, without a fetch.
    fn begin_step(&mut self, insn: &DecodedInsn) {
        calculate();
        let current = self.fetch().ok().map(|(insn, _)| (insn.raw, insn.mnemonic));
        assert_eq!(current, Some((insn.raw, insn.mnemonic)));
        assert_ne!(self.hook, Some(self.cpu.regs[15]));
        self.executed += 1;
        self.memory.time = self.executed;
        self.memory.big_endian = self.cpu.cpsr.e;
    }

    /// Ends a step whose instruction ended with `event`.
    fn finish_step(&mut self, event: Option<String>) -> Step {
        self.event = event;
        self.interrupts = self.memory.lines.take().unwrap_or(self.interrupts);
        if self.event.is_none() && self.interrupts & !self.cpu.cpsr.to_u32() != 0 {
            self.event = Some("interrupt".into());
        }
        if self.event.is_some() {
            Step::Stop
        } else {
            Step::Continue
        }
    }

    fn take_exception(&mut self, exception: ExceptionType) {
        let vectors = self.cpu.cp15.sctlr.vector_base();
        let mut executor = Executor::with_vbar(&mut self.cpu, &mut self.memory, vectors);
        executor.take_exception(exception);
        self.monitor.clear();
    }

    /// Runs up to `budget` instructions with `jit`. An interrupt that a system
    /// instruction unmasked ends the run as in [`RegionEnv::step`].
    pub(super) fn run(&mut self, jit: &mut RegionJit, budget: u32) -> RunExit {
        let exit = jit.run(self, budget);
        if exit != RunExit::Resync {
            return exit;
        }
        let taken = self.interrupts & !self.cpu.cpsr.to_u32();
        assert_ne!(taken, 0, "nothing else needs the owner of the CPU");
        self.event = Some("interrupt".into());
        RunExit::Stop
    }
}

/// Floating-point arithmetic of the embedding, for example for a timer. It
/// raises every exception in the host, and none of them in the guest.
fn calculate() {
    let [zero, one, three] = std::hint::black_box([0f64, 1.0, 3.0]);
    let [least, most] = std::hint::black_box([f64::MIN_POSITIVE, f64::MAX]);
    std::hint::black_box([
        zero / zero,
        one / zero,
        one / three,
        least / three,
        most * three,
    ]);
}

/// The core registers of the other modes.
fn banked_registers(cpu: &Armv7Cpu) -> Vec<u32> {
    [
        &cpu.regs_usr_high[..],
        &cpu.regs_fiq,
        &cpu.regs_irq,
        &cpu.regs_svc,
        &cpu.regs_mon,
        &cpu.regs_abt,
        &cpu.regs_und,
        &[cpu.sp_hyp],
    ]
    .concat()
}

/// The SPSRs of all modes.
fn saved_status(cpu: &Armv7Cpu) -> [u32; 7] {
    [
        &cpu.spsr_fiq,
        &cpu.spsr_irq,
        &cpu.spsr_svc,
        &cpu.spsr_mon,
        &cpu.spsr_abt,
        &cpu.spsr_und,
        &cpu.spsr_hyp,
    ]
    .map(Psr::to_u32)
}

/// Everything a comparison looks at besides RAM.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Observed {
    pub(super) state: RehearsedState,
    pub(super) event: Option<String>,
    pub(super) executed: u64,
    banked_registers: Vec<u32>,
    saved_status: [u32; 7],
    /// Address and size of an open monitor.
    monitor: Option<(u32, u8)>,
    device: Device,
}

impl RegionEnv for TestEnv {
    fn cpu(&mut self) -> &mut Armv7Cpu {
        &mut self.cpu
    }

    fn step(&mut self) -> Step {
        calculate();
        self.executed += 1;
        if self.hook == Some(self.cpu.regs[15]) {
            self.event = Some("hook".into());
            return Step::Stop;
        }
        self.memory.time = self.executed;
        let event = self.execute();
        self.finish_step(event)
    }

    fn step_decoded(&mut self, insn: &DecodedInsn) -> Step {
        let current = self.fetch().ok().map(|(insn, _)| (insn.raw, insn.mnemonic));
        assert_eq!(current, Some((insn.raw, insn.mnemonic)));
        self.step()
    }

    fn step_transfer(&mut self, insn: &DecodedInsn) -> Step {
        self.begin_step(insn);
        let registers = self.cpu.regs;
        let result = system::transfer(&mut self.cpu, &mut self.memory, &mut self.monitor, insn);
        let event = match result {
            Ok(()) => None,
            Err(NoTransfer::Fault(error)) => {
                if self.takes_exceptions {
                    self.cpu.regs = registers;
                }
                self.fault(error)
            }
            Err(NoTransfer::Undefined) if self.takes_exceptions => {
                self.take_exception(ExceptionType::UndefinedInstruction);
                None
            }
            Err(NoTransfer::Undefined) => Some(UNDEFINED.into()),
        };
        self.finish_step(event)
    }

    fn step_undefined(&mut self, insn: &DecodedInsn) -> Step {
        self.begin_step(insn);
        if !self.takes_exceptions {
            return self.finish_step(Some(UNDEFINED.into()));
        }
        self.cpu.instruction_size = insn.size;
        self.take_exception(ExceptionType::UndefinedInstruction);
        self.finish_step(None)
    }

    fn step_access(&mut self, insn: &DecodedInsn, access: SingleAccess) -> (Step, Option<u32>) {
        self.begin_step(insn);
        match access.run(&mut self.memory) {
            Ok(value) => {
                system::pass(&mut self.cpu, insn);
                (self.finish_step(None), Some(value))
            }
            Err(error) => {
                let event = self.fault(error);
                (self.finish_step(event), None)
            }
        }
    }

    fn execute_system(&mut self, insn: &DecodedInsn) -> Outcome {
        calculate();
        let current = self.fetch().ok().map(|(insn, _)| (insn.raw, insn.mnemonic));
        assert_eq!(current, Some((insn.raw, insn.mnemonic)));
        let takes_exception = matches!(
            insn.mnemonic,
            Mnemonic::SVC | Mnemonic::HVC | Mnemonic::BKPT
        );
        if takes_exception && !self.takes_exceptions {
            return Outcome::Incomplete;
        }
        self.memory.big_endian = self.cpu.cpsr.e;
        system::execute(&mut self.cpu, &mut self.memory, &mut self.monitor, insn)
    }

    fn allows_native_state_changes(&self) -> bool {
        self.takes_exceptions
    }

    fn retire(&mut self, instructions: u32) {
        self.executed += u64::from(instructions);
    }

    fn code_identity(&mut self, page: u32) -> Option<u64> {
        self.memory.offset(page).map(|_| u64::from(page))
    }

    fn code_page(&mut self, page: u32, bytes: &mut [u8; PAGE_SIZE]) -> Option<u64> {
        let identity = self.code_identity(page)?;
        let offset = self.memory.offset(page)?;
        bytes.copy_from_slice(&self.memory.bytes[offset..offset + PAGE_SIZE]);
        Some(identity)
    }

    fn loads_code(&mut self, _page: u32) -> bool {
        self.loads_code
    }

    fn ram_page(&mut self, page: u32, usage: DataUse) -> Option<*mut u8> {
        let is_code = self.memory.code_pages.contains(&u64::from(page));
        if !self.is_ram(page, usage) || usage.is_store && is_code {
            return None;
        }
        let offset = self.memory.offset(page)?;
        Some(self.memory.bytes[offset..].as_mut_ptr())
    }

    fn is_ram(&mut self, page: u32, usage: DataUse) -> bool {
        let is_writable = |offset| !usage.is_store || offset < READ_ONLY_OFFSET;
        self.memory.permits(page, usage) && self.memory.offset(page).is_some_and(is_writable)
    }

    fn last_translation(&self) -> TranslationScope {
        TranslationScope {
            is_page: self.has_small_pages,
            global_domain: None,
        }
    }

    fn begin_access(&mut self) -> StaleAddresses {
        std::mem::replace(&mut self.memory.stale, StaleAddresses::None)
    }

    fn code_changes(&mut self) -> CodeChanges {
        if self.memory.changed_code.is_empty() {
            CodeChanges::None
        } else {
            CodeChanges::Ranges(std::mem::take(&mut self.memory.changed_code))
        }
    }

    fn track_code(&mut self, identity: u64) {
        self.memory.code_pages.insert(identity);
    }

    fn untrack_code(&mut self, identity: u64) {
        self.memory.code_pages.remove(&identity);
    }

    fn pending_interrupts(&mut self) -> u32 {
        self.interrupts
    }

    fn exclusive_address(&mut self) -> Option<u32> {
        self.monitor.address
    }

    fn open_exclusive(&mut self, address: u32, size: u8) {
        self.monitor.mark_exclusive(address, size);
    }

    fn close_exclusive(&mut self) {
        self.monitor.clear();
    }

    fn is_shared(&self) -> bool {
        self.shared
    }

    fn has_foreign_stores(&self) -> bool {
        self.shared
    }

    fn store_if_unchanged(
        &mut self,
        address: u32,
        size: u8,
        expected: u64,
        value: u64,
    ) -> Option<bool> {
        assert!(self.shared && address % u32::from(size) == 0);
        let length = usize::from(size);
        let mut current = [0; 8];
        for (index, byte) in current[..length].iter_mut().enumerate() {
            *byte = self.peek(address + index as u32)?;
        }
        let mut data = value.to_le_bytes();
        if self.cpu.cpsr.e {
            // Eight bytes are two words.
            for element in current[..length].chunks_mut(4) {
                element.reverse();
            }
            for element in data[..length].chunks_mut(4) {
                element.reverse();
            }
        }
        let is_unchanged = u64::from_le_bytes(current) == expected;
        let data = &data[..length];
        if !self.exchanges || is_unchanged && self.memory.write(address, data).is_err() {
            if is_unchanged {
                self.monitor.mark_exclusive(address, size);
            }
            return None;
        }
        Some(is_unchanged)
    }

    fn unaligned_fixup(&self) -> bool {
        self.memory.fixup
    }

    fn is_hooked(&self, address: u32) -> bool {
        self.hook == Some(address)
    }

    fn peek(&mut self, address: u32) -> Option<u8> {
        self.memory.read(address).ok().map(|[byte]| byte)
    }
}
