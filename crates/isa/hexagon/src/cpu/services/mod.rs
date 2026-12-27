//! Instructions that the native code of a region leaves to the vCPU, with a
//! function for each of them: system calls and other services, locked
//! accesses, and the instructions of a Monitor. Each of them is alone in its
//! packet, so its function reads the registers before it changes any, and has
//! nothing to buffer or to take back. An instruction with an exception
//! returns it before it changes anything.
use super::*;
use crate::counters;
use crate::decode::{
    self, DmaOperation, GuestTransfer, IcacheOperation, L2GlobalCommand, MemWidth, PacketRules,
    SupervisorTransfer, SystemOperation, TagOperation, ThreadCommand, TlbOperation,
};
use crate::hardware::Hardware;
use hardware::CacheAction;
use std::sync::atomic::{Ordering, fence};

mod events;
mod maintenance;
mod memory;
mod registers;

/// What `HexagonVcpu::step_packet_atomic` returns.
type Outcome = Result<Option<VcpuExit>>;

/// Exception behind a packet with an access for which several entries of the
/// translation buffer match.
const MULTIPLE_TRANSLATIONS: u8 = 0x44;

/// An instruction that is alone in its packet.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Service {
    /// `trap0`, or `trap1` with its register.
    Trap {
        register: Option<u8>,
        number: u8,
    },
    Return,
    LoadLocked {
        dst: u8,
        base: u8,
        width: MemWidth,
    },
    StoreConditional {
        src: u8,
        base: u8,
        width: MemWidth,
        predicate: u8,
    },
    MemoryCopy {
        destination: u8,
        source: u8,
        modifier: u8,
    },
    /// Load through a physical address in two registers.
    PhysicalLoad {
        dst: u8,
        address: [u8; 2],
    },
    Dma(DmaOperation<u8>),
    /// Write of one or two control registers with counters.
    WriteCounters {
        first: u8,
        src: u8,
        pair: bool,
    },
    TransferGuest(GuestTransfer),
    /// Also the controls of interrupts and thread priorities.
    TransferSupervisor(SupervisorTransfer),
    Trace(crate::HexagonTraceInstruction),
    Synchronize,
    InvalidateAddress {
        base: u8,
    },
    InvalidateAll(decode::Cache),
    OperateL2 {
        command: L2GlobalCommand,
        pages: Option<[u8; 2]>,
    },
    /// Lock or unlock a line, with the predicate for the result of a lock.
    LockL2 {
        base: u8,
        predicate: Option<u8>,
    },
    AccessTags(TagOperation<u8>),
    AccessInstructions(IcacheOperation<u8>),
    AccessTranslations(TlbOperation<u8>),
    CommandThreads {
        command: ThreadCommand,
        mask: Option<u8>,
    },
}

impl Service {
    /// The instruction with this encoding. None for all others, and if the
    /// packet is not valid.
    pub(crate) fn of(word: u32, isa: HexagonIsa) -> Option<Self> {
        // V68 PRM section 10.5. The decoder ignores the parse field, but a word
        // with two instructions can equal one of these in all other bits.
        const LAST_WORD: u32 = 0b11 << 14;
        if word & LAST_WORD != LAST_WORD {
            return None;
        }
        let (decoded, _) = decode::packet_word(word, None, isa).ok()?;
        let (insn, opcode) = (decoded.insn, decoded.opcode);
        let service = Self::decode(insn, opcode)?;
        let mut rules = PacketRules::default();
        let valid = isa_supports_insn(isa, &insn, opcode)
            && rules.word(word)
            && rules.accept(&insn, opcode, isa)
            && rules.predicate_error().is_none();
        valid.then_some(service)
    }

    /// The same for the words of a packet.
    pub(crate) fn of_packet(words: &[Option<u32>; 4], isa: HexagonIsa) -> Option<Self> {
        match *words {
            [Some(word), None, None, None] => Self::of(word, isa),
            _ => None,
        }
    }

    fn decode(insn: DecodedInsn, opcode: Option<Opcode>) -> Option<Self> {
        Some(match insn {
            DecodedInsn::Trap0 { imm } => Self::Trap {
                register: None,
                number: imm,
            },
            DecodedInsn::Trap1 { reg, imm } => Self::Trap {
                register: Some(reg),
                number: imm,
            },
            DecodedInsn::Rte => Self::Return,
            DecodedInsn::LoadLocked { dst, base, width } => Self::LoadLocked { dst, base, width },
            DecodedInsn::StoreCond {
                src,
                base,
                width,
                success_pred: Some(predicate),
            } => Self::StoreConditional {
                src,
                base,
                width,
                predicate,
            },
            DecodedInsn::TfrRrCr { dst, src } if matches!(dst, 14 | 15 | 18 | 19 | 30 | 31) => {
                Self::WriteCounters {
                    first: dst,
                    src,
                    pair: false,
                }
            }
            DecodedInsn::TfrRrCrPair { dst, src } if matches!(dst, 14 | 18 | 30) => {
                Self::WriteCounters {
                    first: dst,
                    src,
                    pair: true,
                }
            }
            DecodedInsn::GuestTransfer(access) => Self::TransferGuest(access),
            DecodedInsn::SupervisorTransfer(access) => Self::TransferSupervisor(access),
            DecodedInsn::Trace(trace) => Self::Trace(trace),
            DecodedInsn::System(operation) => Self::decode_system(operation),
            DecodedInsn::Generated(op) if opcode == Some(Opcode::Y2_icinva) => {
                Self::InvalidateAddress {
                    base: op.field(b's')?.value as u8,
                }
            }
            _ if opcode == Some(Opcode::Y2_isync) => Self::Synchronize,
            _ => return None,
        })
    }

    fn decode_system(operation: SystemOperation<u8>) -> Self {
        match operation {
            SystemOperation::Dma(operation) => Self::Dma(operation),
            SystemOperation::MemoryCopy {
                destination,
                source,
                modifier,
            } => Self::MemoryCopy {
                destination,
                source,
                modifier,
            },
            SystemOperation::L2Address { base, predicate } => Self::LockL2 { base, predicate },
            SystemOperation::L2Global { command, pages } => Self::OperateL2 { command, pages },
            SystemOperation::Thread { command, mask } => Self::CommandThreads { command, mask },
            SystemOperation::Invalidate(cache) => Self::InvalidateAll(cache),
            SystemOperation::InstructionCache(operation) => Self::AccessInstructions(operation),
            SystemOperation::CacheTag(operation) => Self::AccessTags(operation),
            SystemOperation::InvalidateAddress { base } => Self::InvalidateAddress { base },
            SystemOperation::Tlb(operation) => Self::AccessTranslations(operation),
            SystemOperation::PhysicalLoad { dst, low, high } => Self::PhysicalLoad {
                dst,
                address: [low, high],
            },
        }
    }
}

/// State at the start of a packet on which its retirement depends. A packet
/// that changes the mode belongs to the one in which it was issued.
struct Issued {
    /// PKTCOUNT leaves out a packet with an exception.
    counter: Option<counters::Policy>,
    /// SYSCFG, the vector context, and whether vectors are enabled.
    config: u32,
    context: usize,
    vectors: bool,
    /// The packet starts an operation on the whole L2 cache.
    starts_global: bool,
}

impl HexagonVcpu {
    /// Execute the packet at the PC, which only has this instruction, with the
    /// result that `step_counted` has. The caller has checked that regions are
    /// allowed and that no event is due. An interrupt that another processor
    /// has posted since then arrives behind the packet.
    pub(crate) fn execute_service(&mut self, service: Service) -> Outcome {
        debug_assert!(self.effects.initial.is_none() && self.packets_until_event() != 0);
        let outcome = self.perform(service);
        *self.effects.multiple.get_mut() = false;
        self.raise(outcome)
    }

    fn perform(&mut self, service: Service) -> Outcome {
        match service {
            Service::Trap { register, number } => self.trap(register, number),
            Service::Return => self.return_from_handler(),
            Service::LoadLocked { dst, base, width } => {
                self.in_order(|cpu| cpu.serve_load_locked(dst, base, width))
            }
            Service::StoreConditional {
                src,
                base,
                width,
                predicate,
            } => self.in_order(|cpu| cpu.serve_store_conditional(src, base, width, predicate)),
            Service::MemoryCopy {
                destination,
                source,
                modifier,
            } => self.in_order(|cpu| cpu.copy_memory(destination, source, modifier)),
            Service::PhysicalLoad { dst, address } => {
                self.in_order(|cpu| cpu.load_physical(dst, address))
            }
            Service::Dma(operation) => self.in_order(|cpu| cpu.command_dma(operation)),
            Service::WriteCounters { first, src, pair } => self.write_counters(first, src, pair),
            Service::TransferGuest(access) => self.transfer_guest(access),
            Service::TransferSupervisor(access) => self.transfer_supervisor(access),
            Service::Trace(trace) => {
                let pc = self.regs.pc();
                self.debugger.trace.publish(trace, pc, &self.regs.r);
                self.retire_service()
            }
            Service::Synchronize => self.in_order(Self::synchronize),
            Service::InvalidateAddress { base } => self.invalidate_address(base),
            Service::InvalidateAll(cache) => self.maintain(CacheAction::All(cache)),
            Service::OperateL2 { command, pages } => {
                let pages = pages.map_or([0; 2], |pages| pages.map(|r| self.general(r)));
                self.maintain(CacheAction::global(command, pages))
            }
            Service::LockL2 { base, predicate } => self.lock_l2(base, predicate),
            Service::AccessTags(operation) => self.access_tags(operation),
            Service::AccessInstructions(operation) => self.access_instructions(operation),
            Service::AccessTranslations(operation) => self.access_translations(operation),
            Service::CommandThreads { command, mask } => self.command_threads(command, mask),
        }
    }

    /// V69 HVX section 3.7: All threads see the packets of a thread in their
    /// order. This is for packets that access memory.
    fn in_order(&mut self, access: impl FnOnce(&mut Self) -> Outcome) -> Outcome {
        let shared = self.shares_memory();
        if shared {
            fence(Ordering::SeqCst);
        }
        let outcome = access(self);
        if shared {
            fence(Ordering::SeqCst);
        }
        outcome
    }

    fn general(&self, register: u8) -> u32 {
        self.regs.r[usize::from(register)]
    }

    /// The hardware for an instruction that only a Monitor can execute.
    fn privileged(&mut self) -> Option<&mut Hardware> {
        self.hardware.as_deref_mut().filter(|hw| hw.monitor())
    }

    fn issued(&self) -> Issued {
        Issued {
            counter: counters::supported(self._isa).then(|| self.packet_counter()),
            ..self.issued_uncounted()
        }
    }

    /// The same for a packet that PKTCOUNT leaves out.
    fn issued_uncounted(&self) -> Issued {
        let (config, context, vectors) = self.hardware().map_or((0, 0, false), |hw| {
            (hw.read(18), hw.vector_index(), hw.hvx_enabled())
        });
        Issued {
            counter: None,
            config,
            context,
            vectors,
            starts_global: false,
        }
    }

    /// Retire a packet that has changed nothing in `Issued`, and continue
    /// behind it.
    fn retire_service(&mut self) -> Outcome {
        self.set_pc(self.regs.pc().wrapping_add(4));
        if *self.effects.multiple.get_mut() {
            let issued = self.issued();
            return self.retire_as(issued);
        }
        self.retire_region_packets(1);
        Ok(None)
    }

    /// Retire any packet. The PC is already the next one.
    fn retire_as(&mut self, issued: Issued) -> Outcome {
        if let Some(hw) = self.hardware.as_deref_mut() {
            hw.retire(issued.config, issued.starts_global);
            hw.project_clocks(&mut self.regs.c);
            if issued.context != hw.vector_index() {
                if issued.vectors {
                    hw.seed_vectors(issued.context, &self.regs);
                }
                hw.select_vectors(hw.vector_index(), &mut self.regs);
            }
        } else {
            if let Some(vm) = &mut self.hvm {
                vm.retire();
            }
            self.clocks.advance_registers(
                self._isa,
                &mut self.regs.c,
                crate::clocks::PACKET_CYCLES,
            );
        }
        self.packets = self.packets.wrapping_add(1);
        if *self.effects.multiple.get_mut() {
            return Ok(Some(VcpuExit::Exception(MULTIPLE_TRANSLATIONS)));
        }
        if let Some(counter) = issued.counter {
            let c = &mut self.regs.c;
            let entry = u64::from(c[18]) | u64::from(c[19]) << 32;
            let count = counter.retire(entry, c[8], false, [None; 2]);
            c[18] = count as u32;
            c[19] = (count >> 32) as u32;
        }
        Ok(None)
    }
}
