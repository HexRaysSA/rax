//! Trial runs for `RAX_JIT_VERIFY`.
//!
//! A trial interprets the instructions that native code is about to run, on a
//! copy of the CPU and with its stores kept aside. It ends before the first
//! instruction whose effect depends on something other than registers and RAM.

use std::cell::RefCell;
use std::collections::HashMap;

use super::config::{TranslationState, region_config};
use super::coprocessor::system_transfer;
use super::{DataUse, PAGE_SIZE, RegionEnv};
use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError, Psr};
use crate::aarch32::execute::instructions::{
    ExceptionType, ExclusiveMonitor, ExecResult, Executor, thumb_restores_cpsr,
};
use crate::aarch32::memory::tlb::EndedTranslations;
use rax_model_arm::ExecutionState;
use rax_model_arm::aarch32::xscale::XscaleState;
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic, ThumbDecoder};
use rax_smir::lower::cross::arm::aarch32::region::RegionConfig;

const PAGE_MASK: u32 = !(PAGE_SIZE as u32 - 1);

/// A byte that an instruction of a trial stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct StoredByte {
    pub(super) address: u32,
    /// Where it belongs in the memory of the host. Several guest addresses can
    /// lead there.
    pub(super) host: usize,
    pub(super) value: u8,
}

/// The architectural state after one instruction of a trial.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct RehearsedState {
    pub(super) regs: [u32; 16],
    pub(super) cpsr: u32,
    pub(super) fpscr: u32,
    pub(super) dregs: [u64; 32],
    /// TPIDRURW, TPIDRURO and TPIDRPRW.
    pub(super) thread_ids: [u32; 3],
    /// SP and LR of the modes, except those that the current mode uses itself:
    /// User, IRQ, Supervisor, Abort and Undefined.
    pub(super) stacks: [[u32; 2]; 5],
    /// The SPSRs of the last four of these modes.
    pub(super) saved_status: [u32; 4],
    pub(super) translation: TranslationState,
    /// DFSR, IFSR, ADFSR, AIFSR, DFAR and IFAR.
    pub(super) faults: [u32; 6],
    /// PMCR, PMCCNTR and PMUSERENR.
    pub(super) performance: [u32; 3],
    pub(super) fpexc: u32,
    /// The registers of the XScale coprocessors.
    pub(super) xscale: XscaleState,
    /// Bytes this instruction stored.
    pub(super) stores: Vec<StoredByte>,
}

impl RehearsedState {
    /// The state of `cpu` after an instruction that made `stores`.
    pub(super) fn new(cpu: &Armv7Cpu, stores: Vec<StoredByte>) -> Self {
        let cp15 = &cpu.cp15;
        RehearsedState {
            regs: cpu.regs,
            cpsr: cpu.cpsr.to_u32(),
            fpscr: cpu.vfp.read_fpscr(),
            dregs: cpu.vfp.dregs,
            thread_ids: [cp15.tpidrurw, cp15.tpidruro, cp15.tpidrprw],
            stacks: [
                cpu.regs_usr,
                cpu.regs_irq,
                cpu.regs_svc,
                cpu.regs_abt,
                cpu.regs_und,
            ],
            saved_status: [&cpu.spsr_irq, &cpu.spsr_svc, &cpu.spsr_abt, &cpu.spsr_und]
                .map(Psr::to_u32),
            translation: TranslationState::of(cpu),
            faults: [
                cp15.dfsr, cp15.ifsr, cp15.adfsr, cp15.aifsr, cp15.dfar, cp15.ifar,
            ],
            performance: [cp15.pmcr, cp15.pmccntr, cp15.pmuserenr],
            fpexc: cpu.vfp.fpexc,
            xscale: cpu.xscale,
            stores,
        }
    }
}

/// Guest RAM with the trial's own stores on top of it. An access to anything
/// else fails.
struct TrialMemory<'a, E> {
    env: RefCell<&'a mut E>,
    /// The host addresses of the RAM pages.
    pages: RefCell<HashMap<(u32, DataUse), Option<*mut u8>>>,
    /// Whether the accesses have the permissions of User mode.
    as_user: bool,
    code: HashMap<u32, Option<Box<[u8; PAGE_SIZE]>>>,
    /// The bytes stored so far, by their host addresses.
    written: HashMap<usize, u8>,
    /// Bytes stored by the current instruction.
    stores: Vec<StoredByte>,
    /// SCTLR.A: an access that is not aligned faults.
    strict_alignment: bool,
    /// [`RegionEnv::unaligned_fixup`].
    unaligned_fixup: bool,
    /// [`RegionEnv::big_endian_data`].
    big_endian: bool,
}

impl<E: RegionEnv> TrialMemory<'_, E> {
    fn check_alignment(&self, address: u32, size: usize) -> Result<(), MemoryError> {
        if self.strict_alignment && address as usize % size != 0 {
            Err(MemoryError::Unaligned(address))
        } else {
            Ok(())
        }
    }

    /// The host address of the byte at `address`.
    fn host(&self, address: u32, is_store: bool) -> Result<*mut u8, MemoryError> {
        let page = address & PAGE_MASK;
        let usage = DataUse {
            is_store,
            as_user: self.as_user,
        };
        let host = *self
            .pages
            .borrow_mut()
            .entry((page, usage))
            .or_insert_with(|| self.env.borrow_mut().ram_page(page, usage));
        let host = host.ok_or(MemoryError::OutOfBounds(address))?;
        // The offset is inside the page.
        Ok(host.wrapping_add((address - page) as usize))
    }

    fn read<const N: usize>(&self, address: u32) -> Result<[u8; N], MemoryError> {
        self.check_alignment(address, N)?;
        let mut bytes = [0; N];
        for (byte, address) in bytes.iter_mut().zip(following(address)) {
            let host = self.host(address, false)?;
            *byte = match self.written.get(&host.addr()) {
                Some(&written) => written,
                // SAFETY: `host` gives the address of a mapped byte of guest
                // RAM, which stays mapped during the borrow of the
                // environment. Only this CPU runs, and it is stopped.
                None => unsafe { std::ptr::read_volatile(host) },
            };
        }
        Ok(bytes)
    }

    fn write(&mut self, address: u32, bytes: &[u8]) -> Result<(), MemoryError> {
        self.check_alignment(address, bytes.len())?;
        for (_, address) in bytes.iter().zip(following(address)) {
            self.host(address, true)?;
        }
        for (&value, address) in bytes.iter().zip(following(address)) {
            let host = self.host(address, true)?.addr();
            self.written.insert(host, value);
            self.stores.push(StoredByte {
                address,
                host,
                value,
            });
        }
        Ok(())
    }

    /// Reads code. The pages with it refuse stores.
    fn halfword_of_code(&mut self, address: u32) -> Option<[u8; 2]> {
        let page = address & PAGE_MASK;
        let env = self.env.get_mut();
        let bytes = self
            .code
            .entry(page)
            .or_insert_with(|| {
                let mut bytes = Box::new([0; PAGE_SIZE]);
                env.code_page(page, &mut bytes).map(|_| bytes)
            })
            .as_deref()?;
        let offset = (address - page) as usize;
        Some([bytes[offset], *bytes.get(offset + 1)?])
    }

    /// Decodes the instruction at the PC as the CPU does.
    fn decode(&mut self, cpu: &Armv7Cpu) -> Option<DecodedInsn> {
        let address = cpu.regs[15];
        let profile = cpu.core_profile();
        let first = self.halfword_of_code(address)?;
        let is_wide = !cpu.cpsr.t
            || profile.has_thumb2()
                && ThumbDecoder::is_32bit_instruction(u16::from_le_bytes(first));
        let mut bytes = [first[0], first[1], 0, 0];
        let mut size = 2;
        if is_wide {
            let second = self.halfword_of_code(address.wrapping_add(2))?;
            bytes[2..].copy_from_slice(&second);
            size = 4;
        }
        let mut decoder = Decoder::new_arm();
        if cpu.cpsr.t {
            decoder.set_state(ExecutionState::Thumb);
        }
        decoder.decode_for_isa(&bytes[..size], profile.isa).ok()
    }
}

/// `address` and the addresses after it.
fn following(address: u32) -> impl Iterator<Item = u32> {
    (0..).map(move |offset| address.wrapping_add(offset))
}

impl<E: RegionEnv> ArmMemory for TrialMemory<'_, E> {
    fn read_word(&self, address: u32) -> Result<u32, MemoryError> {
        let bytes = self.read(address)?;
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
        self.write(address, &bytes)
    }

    fn read_halfword(&self, address: u32) -> Result<u16, MemoryError> {
        let bytes = self.read(address)?;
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
        self.write(address, &bytes)
    }

    fn read_byte(&self, address: u32) -> Result<u8, MemoryError> {
        self.read(address).map(|[byte]| byte)
    }

    fn write_byte(&mut self, address: u32, value: u8) -> Result<(), MemoryError> {
        self.write(address, &[value])
    }

    fn set_user_access(&mut self, user: bool) {
        self.as_user = user;
    }

    fn linux_user_unaligned_fixup(&self) -> bool {
        self.unaligned_fixup
    }
}

/// What the result of an instruction depends on besides registers and RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dependence {
    None,
    /// It opens the exclusive monitor.
    OpensMonitor,
    /// The exclusive monitor.
    Monitor,
    /// Something that a trial does not have.
    Environment,
}

fn dependence(insn: &DecodedInsn, config: &RegionConfig) -> Dependence {
    /// CRn of the thread ID registers.
    const THREAD_ID: u32 = 13;
    let coprocessor = insn.raw >> 8 & 0xf;
    match insn.mnemonic {
        // The registers that native code has are part of the state.
        _ if system_transfer(insn, config, 0).is_some() => Dependence::None,
        // SUBS PC, LR, #0 of T32.
        Mnemonic::ERET if insn.state.is_thumb() && !config.eret_keeps_masks => Dependence::None,
        // The XScale coprocessors.
        Mnemonic::MCR
        | Mnemonic::MRC
        | Mnemonic::MCRR
        | Mnemonic::MRRC
        | Mnemonic::CDP
        | Mnemonic::CDP2
        | Mnemonic::LDC
        | Mnemonic::STC
            if coprocessor < 2 =>
        {
            Dependence::None
        }
        Mnemonic::MCR | Mnemonic::MRC => {
            let is_banked_or_vfp = matches!(coprocessor, 10 | 11);
            if is_banked_or_vfp || coprocessor == 15 && insn.raw >> 16 & 0xf == THREAD_ID {
                Dependence::None
            } else {
                Dependence::Environment
            }
        }
        Mnemonic::LDXR
        | Mnemonic::LDXRB
        | Mnemonic::LDXRH
        | Mnemonic::LDXP
        | Mnemonic::LDAXR
        | Mnemonic::LDAXRB
        | Mnemonic::LDAXRH
        | Mnemonic::LDAXP => Dependence::OpensMonitor,
        Mnemonic::STXR
        | Mnemonic::STXRB
        | Mnemonic::STXRH
        | Mnemonic::STXP
        | Mnemonic::STLXR
        | Mnemonic::STLXRB
        | Mnemonic::STLXRH
        | Mnemonic::STLXP => Dependence::Monitor,
        Mnemonic::MCR2
        | Mnemonic::MRC2
        | Mnemonic::MCRR
        | Mnemonic::MRRC
        | Mnemonic::CDP
        | Mnemonic::CDP2
        | Mnemonic::LDC
        | Mnemonic::STC
        // The environment handles events and changes of the state.
        | Mnemonic::BXJ
        | Mnemonic::RFE
        | Mnemonic::ERET
        | Mnemonic::WFE
        | Mnemonic::WFI
        | Mnemonic::SEV
        | Mnemonic::SEVL
        | Mnemonic::YIELD => Dependence::Environment,
        _ => Dependence::None,
    }
}

/// Interprets up to `instructions` from the current state without changing
/// anything. Returns the state after each of them. The accesses must be to RAM
/// that only this CPU uses, so there is no trial if others can access it.
pub(super) fn rehearse<E: RegionEnv>(
    env: &mut E,
    instructions: u32,
) -> Option<Vec<RehearsedState>> {
    if env.is_shared() {
        return None;
    }
    let big_endian = env.big_endian_data();
    let config = region_config(env);
    let mut cpu = env.cpu().clone();
    let data_order = cpu.has_big_endian_data();
    // The environment translates addresses for the state that it has now.
    let translation = TranslationState::of(&cpu);
    cpu.ended_translations = EndedTranslations::None;
    let mode = cpu.cpsr.mode;
    let unaligned_fixup = env.unaligned_fixup();
    let mut memory = TrialMemory {
        env: RefCell::new(env),
        pages: RefCell::default(),
        as_user: false,
        code: HashMap::new(),
        written: HashMap::new(),
        stores: Vec::new(),
        strict_alignment: cpu.cp15.sctlr.a(),
        unaligned_fixup,
        big_endian,
    };
    // The environment knows whether the monitor is open now, and what a store
    // of this CPU does to it.
    let mut monitor = ExclusiveMonitor::new();
    let mut states = Vec::new();
    for _ in 0..instructions {
        let Some(insn) = memory.decode(&cpu) else {
            break;
        };
        let pc = cpu.regs[15];
        let dependence = dependence(&insn, &config);
        let env = memory.env.get_mut();
        let is_predictable = match dependence {
            Dependence::None | Dependence::OpensMonitor => true,
            Dependence::Monitor => monitor.address.is_some(),
            Dependence::Environment => false,
        };
        if !is_predictable || env.is_hooked(pc) || !env.has_instruction(&insn) {
            break;
        }
        let in_it = cpu.cpsr.t && cpu.cpsr.in_it_block();
        let vector_base = cpu.cp15.sctlr.vector_base();
        let mut executor = Executor::with_vbar(&mut cpu, &mut memory, vector_base);
        executor.exclusive_monitor = monitor;
        let mut restores_it = false;
        let next = match executor.execute(&insn) {
            ExecResult::Continue => Some(pc.wrapping_add(u32::from(insn.size))),
            ExecResult::Branch(target) => {
                // An exception return whose condition fails does not branch.
                restores_it = thumb_restores_cpsr(&insn);
                Some(target)
            }
            // The entry ends the state of an IT block.
            ExecResult::Exception(exception @ ExceptionType::SupervisorCall(_)) => {
                executor.take_exception(exception);
                None
            }
            _ => break,
        };
        monitor = std::mem::take(&mut executor.exclusive_monitor);
        if let Some(next) = next {
            cpu.regs[15] = next;
            if in_it && !restores_it {
                cpu.cpsr.advance_it_state();
            }
        }
        let stores = std::mem::take(&mut memory.stores);
        if !stores.is_empty() {
            monitor.clear();
        }
        states.push(RehearsedState::new(&cpu, stores));
        let is_same_context = cpu.cpsr.mode == mode
            && cpu.has_big_endian_data() == data_order
            && TranslationState::of(&cpu) == translation
            && cpu.ended_translations == EndedTranslations::None;
        if !is_same_context {
            break;
        }
    }
    Some(states)
}
