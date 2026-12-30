//! AArch32 (ARMv7-A, ARM and Thumb state) vCPU for instruction-level
//! embedders.
//!
//! Drives the AArch32 [`Armv7Cpu`] and [`Executor`] over guest memory that the
//! embedder owns completely: there is no SoC device window, interrupt
//! controller, or timer, unlike the S3C64xx machine vCPU
//! (`rax::machine::s3c64xx::runtime::Armv6Vcpu`). The ARMv6/v7
//! short-descriptor MMU configured through CP15 still applies.
//!
//! The fault policy matches the AArch64 instruction engine
//! (`Aarch64Vcpu::new_micro`): `SVC` and `BKPT` are taken
//! architecturally through the vector table, while a memory fault or an
//! UNDEFINED instruction is returned to the embedder at the faulting
//! instruction, which does not retire. `WFI`/`WFE` report [`VcpuExit::Hlt`].

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use vm_memory::GuestMemoryMmap;
#[cfg(test)]
use vm_memory::{Bytes, GuestAddress};

use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError, ProcessorMode, Psr};
use crate::aarch32::execute::instructions::{
    ExceptionType, ExclusiveMonitor, ExecResult, Executor, thumb_restores_cpsr,
};
use crate::aarch32::memory::mmu_v5::{self, V5Access, V5Fault, V5MmuConfig, V5Translation};
use crate::aarch32::memory::mmu_v6::{self, V6Access, V6Fault, V6MmuConfig};
use crate::aarch32::memory::tcm::TcmState;
use rax_checkpoint::{CheckpointPublication, CpuPublication};
use rax_contracts::{MemAccess, OwnerChanges, StopRanges, VCpu, VcpuExit};
use rax_core::attempt::AttemptLog;
use rax_core::error::{Error, GuestMemoryFault, MemoryAccessKind, MemoryFaultKind, Result};
use rax_memory::reservations::MappingReservation;
use rax_memory::reservations::{self, MemoryDomain, Monitor};
use rax_model_arm::aarch32::profile::Aarch32MmuModel;
use rax_model_arm::common::isa::ExecutionState;
use rax_model_arm::common::vfp::Fpscr;
use rax_model_arm::decoder::{DecodedInsn, Decoder, Mnemonic};
use rax_state::snapshot::{Aarch32CpuState, Aarch32Registers, Aarch32SystemRegisters, CpuState};

pub mod context;
pub mod exclusive;
mod jit;

#[cfg(test)]
mod exclusive_tests;

#[cfg(test)]
mod fp_modes_tests;

/// Short-descriptor fault status codes that report a permission or domain
/// violation (ARMv7-A ARM, "Short-descriptor translation table format fault
/// status"): section/page domain faults 0b01001/0b01011 and permission faults
/// 0b01101/0b01111.
fn is_permission_fsr(fsr: u32) -> bool {
    matches!(fsr & 0x40F, 0x9 | 0xB | 0xD | 0xF)
}

/// Guest memory through the CP15-configured MMU. Physical addresses index the
/// embedder's guest memory directly; an access with no backing fails with the
/// first inaccessible physical byte.
struct EmbedBridge {
    mem: Arc<GuestMemoryMmap>,
    exclusive: Monitor,
    state: RefCell<BridgeState>,
    tcm: RefCell<TcmState>,
}

struct BridgeState {
    mmu_model: Aarch32MmuModel,
    mmu: V6MmuConfig,
    v5_mmu: V5MmuConfig,
    privileged: bool,
    big_endian_data: bool,
    /// The fault that made the last failing access fail.
    fault: Option<GuestMemoryFault>,
    /// Architectural VMSAv4/v5 fault metadata to latch into CP15 DFSR/IFSR/FAR.
    v5_fault: Option<(V5Fault, MemoryAccessKind)>,
}

impl Default for BridgeState {
    fn default() -> Self {
        Self {
            mmu_model: Aarch32MmuModel::VmsaV6V7Short,
            mmu: V6MmuConfig::default(),
            v5_mmu: V5MmuConfig::default(),
            privileged: false,
            big_endian_data: false,
            fault: None,
            v5_fault: None,
        }
    }
}

impl BridgeState {
    fn for_cpu(cpu: &Armv7Cpu) -> Self {
        let cp = &cpu.cp15;
        let mmu_model = cpu.core_profile().mmu;
        Self {
            mmu_model,
            mmu: V6MmuConfig {
                enabled: cp.sctlr.m(),
                ttbr0: cp.ttbr0 as u32,
                ttbr1: cp.ttbr1 as u32,
                ttbcr_n: cp.ttbcr & 0x7,
                dacr: cp.dacr,
                afe: false,
            },
            v5_mmu: V5MmuConfig {
                enabled: cp.sctlr.m(),
                sctlr_s: cp.sctlr.s(),
                sctlr_r: cp.sctlr.r(),
                ttbr0: cp.ttbr0 as u32,
                dacr: cp.dacr,
                fcseidr: cp.fcseidr,
            },
            privileged: cpu.cpsr.mode != ProcessorMode::User as u8,
            big_endian_data: cpu.has_big_endian_data(),
            fault: None,
            v5_fault: None,
        }
    }
}

impl EmbedBridge {
    fn fail(&self, fault: GuestMemoryFault) -> MemoryError {
        self.state.borrow_mut().fault = Some(fault);
        MemoryError::BusError(fault.address as u32)
    }

    /// Translates `va` for `access`, returning `(mva, pa)` and recording an MMU fault.
    fn translate_mva_pa(
        &self,
        va: u32,
        access: MemoryAccessKind,
    ) -> std::result::Result<(u32, u32), MemoryError> {
        let (mmu_model, mmu, v5_mmu, privileged) = {
            let state = self.state.borrow();
            (state.mmu_model, state.mmu, state.v5_mmu, state.privileged)
        };
        if mmu_model == Aarch32MmuModel::VmsaV4V5 {
            self.translate_with_v5(v5_mmu, privileged, va, access)
                .map(|V5Translation { mva, pa, .. }| (mva, pa))
                .map_err(|(v5_fault, fault)| {
                    self.state.borrow_mut().v5_fault = Some((v5_fault, access));
                    self.fail(fault)
                })
        } else {
            self.translate_with(mmu, privileged, va, access)
                .map(|pa| (va, pa))
                .map_err(|fault| self.fail(fault))
        }
    }

    /// Translates `va` for `access`, recording an MMU fault.
    fn translate(
        &self,
        va: u32,
        access: MemoryAccessKind,
    ) -> std::result::Result<u32, MemoryError> {
        self.translate_mva_pa(va, access).map(|(_, pa)| pa)
    }

    fn translate_with_v5(
        &self,
        mmu: V5MmuConfig,
        privileged: bool,
        va: u32,
        access: MemoryAccessKind,
    ) -> std::result::Result<V5Translation, (V5Fault, GuestMemoryFault)> {
        let v5 = match access {
            MemoryAccessKind::Read => V5Access::Read,
            MemoryAccessKind::Write => V5Access::Write,
            MemoryAccessKind::Fetch => V5Access::Execute,
        };
        let walk = |pa: u32| -> Option<u32> {
            let mut buf = [0u8; 4];
            self.exclusive
                .read_protected(&self.mem, u64::from(pa), &mut buf)
                .ok()?;
            Some(u32::from_le_bytes(buf))
        };
        mmu_v5::translate_v5(&mmu, va, privileged, v5, walk).map_err(|v5_fault| {
            let guest_fault = GuestMemoryFault {
                address: u64::from(va),
                size: 0,
                access,
                kind: if is_permission_fsr(v5_fault.fsr) {
                    MemoryFaultKind::Permission
                } else {
                    MemoryFaultKind::Other
                },
            };
            (v5_fault, guest_fault)
        })
    }

    fn translate_with(
        &self,
        mmu: V6MmuConfig,
        privileged: bool,
        va: u32,
        access: MemoryAccessKind,
    ) -> std::result::Result<u32, GuestMemoryFault> {
        if !mmu.enabled {
            return Ok(va);
        }
        let v6 = match access {
            MemoryAccessKind::Read => V6Access::Read,
            MemoryAccessKind::Write => V6Access::Write,
            MemoryAccessKind::Fetch => V6Access::Execute,
        };
        let walk = |pa: u32| -> Option<u32> {
            let mut buf = [0u8; 4];
            self.exclusive
                .read_protected(&self.mem, u64::from(pa), &mut buf)
                .ok()?;
            Some(u32::from_le_bytes(buf))
        };
        mmu_v6::translate_v6(&mmu, va, privileged, v6, walk)
            .map(|t| t.pa)
            .map_err(|V6Fault { fsr, .. }| {
                // A guest translation fault is not missing host backing.
                GuestMemoryFault {
                    address: u64::from(va),
                    size: 0,
                    access,
                    kind: if is_permission_fsr(fsr) {
                        MemoryFaultKind::Permission
                    } else {
                        MemoryFaultKind::Other
                    },
                }
            })
    }

    fn read(
        &self,
        va: u32,
        buf: &mut [u8],
        access: MemoryAccessKind,
    ) -> std::result::Result<(), MemoryError> {
        let (mva, pa) = self.translate_mva_pa(va, access)?;
        {
            let tcm = self.tcm.borrow();
            let hit = match access {
                MemoryAccessKind::Fetch => tcm.try_fetch(mva, buf),
                MemoryAccessKind::Read => tcm.try_read_data(mva, buf),
                MemoryAccessKind::Write => false,
            };
            if hit {
                return Ok(());
            }
        }
        let read = |pa: u32, buf: &mut [u8]| {
            let len = buf.len();
            self.exclusive
                .read_protected(&self.mem, u64::from(pa), buf)
                .map_err(|error| self.fail(physical_fault(pa, len, access, error)))
        };
        let second = mmu_v6::second_part(va, pa, buf.len(), |va| self.translate(va, access))?;
        let Some(second) = second else {
            return read(pa, buf);
        };
        let (start, end) = buf.split_at_mut(second.offset);
        read(pa, start)?;
        read(second.pa, end)
    }

    fn write(&self, va: u32, data: &[u8]) -> std::result::Result<(), MemoryError> {
        let access = MemoryAccessKind::Write;
        let (mva, pa) = self.translate_mva_pa(va, access)?;
        if self.tcm.borrow_mut().try_write_data(mva, data) {
            return Ok(());
        }
        let write = |pa: u32, data: &[u8]| {
            self.exclusive
                .write(&self.mem, u64::from(pa), data)
                .map_err(|error| self.fail(physical_fault(pa, data.len(), access, error)))
        };
        let second = mmu_v6::second_part(va, pa, data.len(), |va| self.translate(va, access))?;
        let Some(second) = second else {
            return write(pa, data);
        };
        // Nothing is written if one of the parts has no RAM.
        let (start, end) = data.split_at(second.offset);
        reservations::preflight_write(&self.mem, u64::from(second.pa), end.len())
            .map_err(|error| self.fail(physical_fault(second.pa, end.len(), access, error)))?;
        write(pa, start)?;
        write(second.pa, end)
    }

    fn fetch_halfword(&self, va: u32) -> std::result::Result<u16, MemoryError> {
        let mut b = [0u8; 2];
        self.read(va, &mut b, MemoryAccessKind::Fetch)?;
        Ok(u16::from_le_bytes(b))
    }

    fn fetch_word(&self, va: u32) -> std::result::Result<u32, MemoryError> {
        let mut b = [0u8; 4];
        self.read(va, &mut b, MemoryAccessKind::Fetch)?;
        Ok(u32::from_le_bytes(b))
    }
}

/// The fault for a physical access `[pa, pa + len)` that `error` rejected:
/// the first inaccessible byte is past the bytes that were available.
fn physical_fault(
    pa: u32,
    len: usize,
    access: MemoryAccessKind,
    error: vm_memory::GuestMemoryError,
) -> GuestMemoryFault {
    let address = match error {
        vm_memory::GuestMemoryError::PartialBuffer { completed, .. } => {
            u64::from(pa).saturating_add(completed as u64)
        }
        vm_memory::GuestMemoryError::InvalidGuestAddress(address) => address.0,
        _ => u64::from(pa),
    };
    GuestMemoryFault::unmapped(address, len, access)
}

impl ArmMemory for EmbedBridge {
    fn write_jazelle_words(
        &mut self,
        words: &[(u32, u32)],
    ) -> std::result::Result<(), (u32, MemoryError)> {
        let access = MemoryAccessKind::Write;
        let big_endian = self.state.borrow().big_endian_data;
        let mut stores = Vec::with_capacity(words.len());
        // Retain translations: an earlier store may itself alias a page table.
        for &(va, value) in words {
            let (mva, pa) = self.translate_mva_pa(va, access).map_err(|e| (va, e))?;
            if !self.tcm.borrow().contains_data(mva, 4) {
                reservations::preflight_write(&self.mem, u64::from(pa), 4)
                    .map_err(|e| (va, self.fail(physical_fault(pa, 4, access, e))))?;
            }
            let bytes = if big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            };
            stores.push((va, mva, pa, bytes));
        }
        for (va, mva, pa, bytes) in stores {
            if !self.tcm.borrow_mut().try_write_data(mva, &bytes) {
                self.exclusive
                    .write(&self.mem, u64::from(pa), &bytes)
                    .map_err(|e| (va, self.fail(physical_fault(pa, 4, access, e))))?;
            }
        }
        Ok(())
    }

    fn load_exclusive(
        &mut self,
        addr: u32,
        size: u8,
    ) -> Option<std::result::Result<u64, MemoryError>> {
        let access = MemoryAccessKind::Read;
        let result = self.translate(addr, access).and_then(|pa| {
            let big_endian = self.state.borrow().big_endian_data;
            exclusive::load(&self.exclusive, &self.mem, pa, size, big_endian)
                .map_err(|error| self.fail(physical_fault(pa, usize::from(size), access, error)))
        });
        if result.is_err() {
            self.exclusive.clear();
        }
        Some(result)
    }

    fn store_exclusive(
        &mut self,
        addr: u32,
        size: u8,
        value: u64,
    ) -> Option<std::result::Result<bool, MemoryError>> {
        let access = MemoryAccessKind::Write;
        let result = self.translate(addr, access).and_then(|pa| {
            let big_endian = self.state.borrow().big_endian_data;
            exclusive::store(&self.exclusive, &self.mem, pa, size, value, big_endian)
                .map_err(|error| self.fail(physical_fault(pa, usize::from(size), access, error)))
        });
        if result.is_err() {
            self.exclusive.clear();
        }
        Some(result)
    }

    fn clear_exclusive(&mut self) {
        self.exclusive.clear();
    }

    fn atomic_swap_byte(&mut self, addr: u32, value: u8) -> std::result::Result<u8, MemoryError> {
        let access = MemoryAccessKind::Write;
        let (mva, pa) = self.translate_mva_pa(addr, access)?;
        let mut old = [0u8; 1];
        if self.tcm.borrow().try_read_data(mva, &mut old) {
            let _ = self.tcm.borrow_mut().try_write_data(mva, &[value]);
            return Ok(old[0]);
        }
        let ptr = rax_memory::atomic_ram::contiguous_host_ptr(&self.mem, u64::from(pa), 1)
            .ok_or_else(|| {
                self.fail(physical_fault(
                    pa,
                    1,
                    access,
                    vm_memory::GuestMemoryError::InvalidGuestAddress(vm_memory::GuestAddress(
                        u64::from(pa),
                    )),
                ))
            })?;
        // SAFETY: `contiguous_host_ptr` verified 1 mapped byte inside `self.mem`.
        let prev = unsafe {
            rax_memory::atomic_ram::atomic_rmw_le_ptr(
                ptr,
                1,
                rax_memory::atomic_ram::RamAtomicOp::Swap,
                u64::from(value),
                Ordering::SeqCst,
            )
        } as u8;
        MemoryDomain::for_memory(&self.mem).notify_host_write(ptr as usize, 1);
        rax_memory::code_pages::CodePageDirectory::for_memory(&self.mem).notify_write_host(
            ptr as usize,
            1,
            None,
        );
        Ok(prev)
    }

    fn atomic_swap_word(&mut self, addr: u32, value: u32) -> std::result::Result<u32, MemoryError> {
        let access = MemoryAccessKind::Write;
        let (mva, pa) = self.translate_mva_pa(addr, access)?;
        let big_endian = self.state.borrow().big_endian_data;
        let mut old = [0u8; 4];
        if self.tcm.borrow().try_read_data(mva, &mut old) {
            let bytes = if big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            };
            let _ = self.tcm.borrow_mut().try_write_data(mva, &bytes);
            return Ok(if big_endian {
                u32::from_be_bytes(old)
            } else {
                u32::from_le_bytes(old)
            });
        }
        if let Some(ptr) = rax_memory::atomic_ram::contiguous_host_ptr(&self.mem, u64::from(pa), 4)
        {
            let le_val = if big_endian {
                value.swap_bytes()
            } else {
                value
            };
            // SAFETY: `contiguous_host_ptr` verified 4 mapped bytes inside `self.mem`.
            let prev_le = unsafe {
                rax_memory::atomic_ram::atomic_rmw_le_ptr(
                    ptr,
                    4,
                    rax_memory::atomic_ram::RamAtomicOp::Swap,
                    u64::from(le_val),
                    Ordering::SeqCst,
                )
            } as u32;
            MemoryDomain::for_memory(&self.mem).notify_host_write(ptr as usize, 4);
            rax_memory::code_pages::CodePageDirectory::for_memory(&self.mem).notify_write_host(
                ptr as usize,
                4,
                None,
            );
            Ok(if big_endian {
                prev_le.swap_bytes()
            } else {
                prev_le
            })
        } else {
            let prev = self.read_word(addr)?;
            self.write_word(addr, value)?;
            Ok(prev)
        }
    }

    fn read_word(&self, addr: u32) -> std::result::Result<u32, MemoryError> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b, MemoryAccessKind::Read)?;
        Ok(if self.state.borrow().big_endian_data {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    fn write_word(&mut self, addr: u32, value: u32) -> std::result::Result<(), MemoryError> {
        let bytes = if self.state.borrow().big_endian_data {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.write(addr, &bytes)
    }

    fn read_halfword(&self, addr: u32) -> std::result::Result<u16, MemoryError> {
        let mut b = [0u8; 2];
        self.read(addr, &mut b, MemoryAccessKind::Read)?;
        Ok(if self.state.borrow().big_endian_data {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    fn write_halfword(&mut self, addr: u32, value: u16) -> std::result::Result<(), MemoryError> {
        let bytes = if self.state.borrow().big_endian_data {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        };
        self.write(addr, &bytes)
    }

    fn read_byte(&self, addr: u32) -> std::result::Result<u8, MemoryError> {
        let mut b = [0u8; 1];
        self.read(addr, &mut b, MemoryAccessKind::Read)?;
        Ok(b[0])
    }

    fn fetch_byte(&self, addr: u32) -> std::result::Result<u8, MemoryError> {
        let mut b = [0u8; 1];
        self.read(addr, &mut b, MemoryAccessKind::Fetch)?;
        Ok(b[0])
    }

    fn write_byte(&mut self, addr: u32, value: u8) -> std::result::Result<(), MemoryError> {
        self.write(addr, &[value])
    }
}

/// AArch32 vCPU for embedders that own the whole address space.
pub struct Aarch32Vcpu {
    id: u32,
    cpu: Armv7Cpu,
    bridge: EmbedBridge,
    decoder: Decoder,
    excl: ExclusiveMonitor,
    insn_count: u64,
    /// Exceptions of instructions that did not retire.
    exception_entries: u64,
    checkpoint_publication: Option<context::PreparedExclusive>,
    native: jit::NativeExecution,
}

impl Aarch32Vcpu {
    /// Creates a vCPU over `mem` in the ARMv7 reset state (Supervisor mode,
    /// ARM state, MMU off).
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>) -> Self {
        let mut cpu = Armv7Cpu::new();
        cpu.standalone_hstr = Some(0);
        let exclusive = MemoryDomain::for_memory(&mem).register();
        Aarch32Vcpu {
            id,
            cpu,
            native: jit::NativeExecution::new(mem.clone(), exclusive.clone()),
            bridge: EmbedBridge {
                exclusive,
                mem,
                state: RefCell::new(BridgeState::default()),
                tcm: RefCell::new(TcmState::default()),
            },
            decoder: Decoder::new_aarch32(),
            excl: ExclusiveMonitor::default(),
            insn_count: 0,
            exception_entries: 0,
            checkpoint_publication: None,
        }
    }

    /// Access debugger-side word latches on an ARM926EJ-S core.
    pub fn dcc(&mut self) -> Option<&mut crate::aarch32::system::dcc::Dcc> {
        self.cpu
            .core_profile()
            .has_jazelle_dbx()
            .then_some(&mut self.cpu.dcc)
    }

    /// Configure the 32-bit ARM ISA/FP profile for this vCPU.
    pub fn configure_isa(&mut self, isa: rax_core::guest::Aarch32Isa) {
        self.cpu.configure_fp_profile(isa);
        self.clear_jit_cache();
    }

    /// Configure an explicit [`Aarch32CoreProfile`](crate::aarch32::profile::Aarch32CoreProfile)
    /// (for example `ARM926EJ-S` with or without `VFP9-S`).
    pub fn configure_core_profile(&mut self, profile: crate::aarch32::profile::Aarch32CoreProfile) {
        self.cpu.configure_core_profile(profile);
        self.clear_jit_cache();
    }

    pub fn configure_fp_profile(&mut self, isa: rax_core::guest::Aarch32Isa) {
        self.configure_isa(isa);
    }

    /// Enable or disable native code in [`VCpu::run`].
    pub fn set_jit_enabled(&mut self, on: bool) {
        self.native.set_enabled(on);
    }

    /// Returns whether [`VCpu::run`] uses native code. This is never the case
    /// in builds without `smir-jit`.
    pub fn jit_enabled(&self) -> bool {
        self.native.enabled()
    }

    /// Drop all native code. Changes of guest memory do not require this.
    pub fn clear_jit_cache(&mut self) {
        self.native.clear();
    }

    /// Number of instructions that native code completed.
    pub fn jit_hits(&self) -> u64 {
        self.native.stats().native_instructions
    }

    /// Number of regions compiled into native code.
    pub fn jit_compiles(&self) -> u64 {
        self.native.stats().compiled
    }

    /// Refreshes the bridge's MMU and data-access state before the instruction.
    fn sync_mmu(&mut self) {
        *self.bridge.state.borrow_mut() = BridgeState::for_cpu(&self.cpu);
    }

    fn check_publication(&self) -> Result<()> {
        if self
            .checkpoint_publication
            .as_ref()
            .is_some_and(|pending| !pending.completed.load(Ordering::Acquire))
        {
            return Err(Error::InvalidConfig(
                "AArch32 checkpoint CPU has not been published".into(),
            ));
        }
        Ok(())
    }

    /// The fault the bridge recorded for a failed access, or a generic one
    /// at `addr` when the executor reported a failure the bridge did not see
    /// (for example an alignment check).
    fn take_fault(&mut self, addr: u32, access: MemoryAccessKind) -> Error {
        let mut bridge_state = self.bridge.state.borrow_mut();
        if let Some((v5_fault, kind)) = bridge_state.v5_fault.take() {
            match kind {
                MemoryAccessKind::Fetch => {
                    // ARM DDI 0198E §2.3.7: Prefetch Aborts update IFSR, not FAR.
                    self.cpu.cp15.ifsr = v5_fault.fsr & 0xF;
                }
                MemoryAccessKind::Read | MemoryAccessKind::Write => {
                    self.cpu.cp15.dfsr = v5_fault.to_dfsr();
                    self.cpu.cp15.dfar = v5_fault.mva;
                }
            }
        }
        let fault = bridge_state.fault.take().unwrap_or(GuestMemoryFault {
            address: u64::from(addr),
            size: 0,
            access,
            kind: MemoryFaultKind::Other,
        });
        Error::GuestAccess(fault)
    }

    fn take_exception(&mut self, exception: ExceptionType) {
        let vbar = self.cpu.cp15.sctlr.vector_base();
        let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
        exec.exclusive_monitor = self.excl.clone();
        exec.take_exception(exception);
        self.excl = exec.exclusive_monitor.clone();
    }

    /// Takes the exception of an instruction that does not retire.
    fn take_exception_instead(&mut self, exception: ExceptionType) {
        self.take_exception(exception);
        self.exception_entries = self.exception_entries.wrapping_add(1);
    }

    fn undefined(&self, pc: u32, raw: u32) -> Error {
        Error::InvalidInstruction {
            pc: u64::from(pc),
            diagnosis: format!("undefined AArch32 encoding {raw:#x}"),
        }
    }

    /// Executes one instruction.
    fn step_one(&mut self) -> Result<Option<VcpuExit>> {
        self.check_publication()?;
        self.checkpoint_publication = None;
        if self.cpu.poll_wait(false, false) {
            // This embedder has no interrupt source.
            return Ok(Some(VcpuExit::Hlt));
        }
        if let Some(exception) = ExceptionType::for_illegal_aarch32_state(&self.cpu) {
            self.take_exception_instead(exception);
            return Ok(None);
        }
        self.sync_mmu();
        self.cpu.begin_attempt();
        let pc = self.cpu.regs[15];
        let profile = self.cpu.core_profile();
        let has_tcm = profile.has_tcm();

        if self.cpu.cpsr.j {
            if !profile.has_jazelle_dbx() || self.cpu.cpsr.t {
                return Err(self.undefined(pc, 0));
            }
            if has_tcm {
                std::mem::swap(&mut self.cpu.tcm, &mut *self.bridge.tcm.borrow_mut());
            }
            let vbar = self.cpu.cp15.sctlr.vector_base();
            let outcome = {
                let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
                exec.exclusive_monitor = self.excl.clone();
                let res = exec.step_jazelle();
                self.excl = exec.exclusive_monitor.clone();
                res
            };
            if has_tcm {
                std::mem::swap(&mut self.cpu.tcm, &mut *self.bridge.tcm.borrow_mut());
            }
            use crate::aarch32::execute::jazelle::JazelleStepResult;
            return match outcome {
                JazelleStepResult::Continue(next_pc) | JazelleStepResult::TrapToArm(next_pc) => {
                    self.cpu.regs[15] = next_pc;
                    self.insn_count = self.insn_count.wrapping_add(1);
                    Ok(None)
                }
                JazelleStepResult::PrefetchFault { addr, .. } => {
                    Err(self.take_fault(addr, MemoryAccessKind::Fetch))
                }
                JazelleStepResult::DataFault { addr, write, .. } => Err(self.take_fault(
                    addr,
                    if write {
                        MemoryAccessKind::Write
                    } else {
                        MemoryAccessKind::Read
                    },
                )),
            };
        }

        let is_thumb = self.cpu.cpsr.t;

        // Decode bytes stay in memory order: a 32-bit Thumb instruction is
        // hw1 then hw2.
        let mut len = 4u32;
        let mut bytes = [0u8; 4];
        if has_tcm {
            std::mem::swap(&mut self.cpu.tcm, &mut *self.bridge.tcm.borrow_mut());
        }
        let fetch_res: Result<u32> = if is_thumb {
            match self.bridge.fetch_halfword(pc) {
                Ok(hw1) => {
                    bytes[..2].copy_from_slice(&hw1.to_le_bytes());
                    if profile.has_thumb2() && (hw1 >> 11) >= 0x1D {
                        match self.bridge.fetch_halfword(pc.wrapping_add(2)) {
                            Ok(hw2) => {
                                bytes[2..].copy_from_slice(&hw2.to_le_bytes());
                                Ok((u32::from(hw1) << 16) | u32::from(hw2))
                            }
                            Err(_) => {
                                Err(self.take_fault(pc.wrapping_add(2), MemoryAccessKind::Fetch))
                            }
                        }
                    } else {
                        len = 2;
                        Ok(u32::from(hw1))
                    }
                }
                Err(_) => Err(self.take_fault(pc, MemoryAccessKind::Fetch)),
            }
        } else {
            match self.bridge.fetch_word(pc) {
                Ok(word) => {
                    bytes = word.to_le_bytes();
                    Ok(word)
                }
                Err(_) => Err(self.take_fault(pc, MemoryAccessKind::Fetch)),
            }
        };
        let raw = match fetch_res {
            Ok(raw) => raw,
            Err(err) => {
                if has_tcm {
                    std::mem::swap(&mut self.cpu.tcm, &mut *self.bridge.tcm.borrow_mut());
                }
                return Err(err);
            }
        };

        if has_tcm {
            std::mem::swap(&mut self.cpu.tcm, &mut *self.bridge.tcm.borrow_mut());
        }
        self.cpu.attempts.fetched(&bytes[..len as usize]);

        self.decoder.set_state(if is_thumb {
            ExecutionState::Thumb
        } else {
            ExecutionState::Aarch32
        });
        let decoded = self
            .decoder
            .decode_for_isa(&bytes[..len as usize], profile.isa);
        match decoded {
            Ok(insn) => self.execute(&insn),
            Err(_) => Err(self.undefined(pc, raw)),
        }
    }

    /// Executes the instruction at the PC, whose decoding is `insn`.
    fn execute(&mut self, insn: &DecodedInsn) -> Result<Option<VcpuExit>> {
        let pc = self.cpu.regs[15];
        let len = u32::from(insn.size);
        let has_tcm = self.cpu.core_profile().has_tcm();
        // MCR and MRC access `self.cpu.tcm` through CP15 c9 and perform no
        // bus accesses. For all others the bridge serves the TCMs.
        let coproc_reg_xfer = matches!(
            insn.mnemonic,
            Mnemonic::MCR | Mnemonic::MRC | Mnemonic::MCR2 | Mnemonic::MRC2
        );
        if has_tcm && !coproc_reg_xfer {
            std::mem::swap(&mut self.cpu.tcm, &mut *self.bridge.tcm.borrow_mut());
        }

        let vbar = self.cpu.cp15.sctlr.vector_base();
        let advance_it = self.cpu.cpsr.t && self.cpu.cpsr.in_it_block();
        let snapshot = (self.cpu.regs, self.cpu.cpsr.clone());
        let result = {
            let mut exec = Executor::with_vbar(&mut self.cpu, &mut self.bridge, vbar);
            // The exclusive monitor survives across instructions (the
            // executor is rebuilt for each one).
            exec.exclusive_monitor = self.excl.clone();
            let result = exec.execute_for_vcpu(insn);
            self.excl = exec.exclusive_monitor.clone();
            result
        };
        if has_tcm && !coproc_reg_xfer {
            std::mem::swap(&mut self.cpu.tcm, &mut *self.bridge.tcm.borrow_mut());
        }
        if coproc_reg_xfer && matches!(result, ExecResult::Continue) {
            self.follow_tlb_maintenance(insn);
        }

        let retired = match result {
            ExecResult::Continue => {
                self.cpu.regs[15] = pc.wrapping_add(len);
                if advance_it {
                    self.cpu.cpsr.advance_it_state();
                }
                None
            }
            ExecResult::Branch(target) => {
                // Interworking (`CPSR.T`) and pre-v6/v7 PC masking are resolved
                // inside `Executor` (`alu_write_pc` / `load_write_pc` / `bx_write_pc`);
                // RFE restores CPSR directly and requires halfword alignment.
                self.cpu.regs[15] = if insn.mnemonic == Mnemonic::RFE {
                    target & !1
                } else {
                    target
                };
                if advance_it && !thumb_restores_cpsr(insn) {
                    self.cpu.cpsr.advance_it_state();
                }
                None
            }
            ExecResult::Halt => {
                self.cpu.regs[15] = pc.wrapping_add(len);
                if advance_it {
                    self.cpu.cpsr.advance_it_state();
                }
                self.cpu.halt(insn.mnemonic == Mnemonic::WFE);
                Some(VcpuExit::Hlt)
            }
            ExecResult::Exception(
                exception @ (ExceptionType::UndefinedInstruction
                | ExceptionType::FloatingPoint(_)
                | ExceptionType::HypervisorTrap { .. }),
            ) => {
                // These exceptions leave the faulting instruction at its
                // original boundary when banking the exception frame.
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.take_exception_instead(exception);
                return Ok(None);
            }
            ExecResult::FpAccessTrap {
                target_el,
                syndrome,
                undefined,
            } => {
                if target_el != 2 {
                    return Err(Error::InvalidConfig(
                        "standalone A32 PE cannot enter an A64 higher EL".into(),
                    ));
                }
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.take_exception_instead(ExceptionType::HypervisorTrap {
                    syndrome,
                    undefined,
                });
                return Ok(None);
            }
            ExecResult::Undefined => {
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                return Err(self.undefined(pc, insn.raw));
            }
            ExecResult::Exception(exception) => {
                // PC still addresses the instruction; the exception entry
                // computes the return address from it.
                self.take_exception(exception);
                None
            }
            ExecResult::MemoryFault(_) => {
                // The access failed before the instruction retired.
                (self.cpu.regs, self.cpu.cpsr) = snapshot;
                self.cpu.regs[15] = pc;
                return Err(self.take_fault(pc, MemoryAccessKind::Read));
            }
        };
        self.insn_count = self.insn_count.wrapping_add(1);
        Ok(retired)
    }
}

impl VCpu for Aarch32Vcpu {
    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(rax_contracts::backend_context::AARCH32_CONTEXT)
    }

    fn validate_legacy_checkpoint_frontier(&self) -> Result<()> {
        self.cpu.validate_legacy_event_checkpoint(self.id)
    }

    fn capture_backend_context(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.backend_context(self.bridge.exclusive.get())
    }

    fn capture_backend_context_for_mapping(
        &self,
        memory: &GuestMemoryMmap,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.backend_context(
            self.bridge
                .exclusive
                .get()
                .filter(|&right| self.bridge.exclusive.same_backing(memory, right)),
        )
    }

    fn mapping_reservation(&self) -> Option<MappingReservation> {
        Some(self.bridge.exclusive.mapping_witness())
    }

    fn reconcile_mapping_reservation(&mut self, source: &MappingReservation) -> Result<()> {
        if !self.bridge.exclusive.retain_from(source) {
            self.excl.clear();
        }
        Ok(())
    }

    fn capture_backend_context_in_scope(
        &self,
        scope: &CheckpointPublication<'_>,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        self.backend_context(scope.capture_reservation(&self.bridge.exclusive)?)
    }

    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
        _resources: &rax_checkpoint::resources::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_context(state, emulator, context)?;
        let Some(context) = context else {
            return Ok(None);
        };
        let candidate = self.prepare_context_replacement(&context.data)?;
        Ok(Some(Box::new(candidate)))
    }

    fn prepare_checkpoint_publication<'scope, 'bindings>(
        &mut self,
        scope: &'scope CheckpointPublication<'bindings>,
    ) -> Result<CpuPublication<'scope, 'bindings>> {
        match &self.checkpoint_publication {
            Some(pending) if !pending.completed.load(Ordering::Acquire) => scope.prepare_memory(
                self.bridge.exclusive.clone(),
                pending.physical,
                pending.completed.clone(),
            ),
            _ => Ok(scope.empty()),
        }
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        if let Some(context) = context {
            if context.kind != rax_contracts::backend_context::AARCH32_CONTEXT {
                return Err(Error::InvalidConfig(
                    "AArch32 checkpoint context producer differs from target backend".into(),
                ));
            }
            self.validate_context_record(state, &context.data, emulator)?;
        }
        Ok(())
    }

    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        if let Some(context) = context {
            self.restore_context(&context.data)
        } else {
            self.set_state(state)?;
            self.set_emulator_state(emulator)
        }
    }
    fn run(&mut self) -> Result<VcpuExit> {
        self.run_to_exit()
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.step_one()
    }

    fn step_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.advance(budget, until, attempted, OwnerChanges::Possible)
    }

    fn continue_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.advance(budget, until, attempted, OwnerChanges::None)
    }

    fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) -> bool {
        self.native.set_stop_ranges(stops);
        true
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    fn attempt_log(&mut self) -> Option<&mut AttemptLog> {
        Some(&mut self.cpu.attempts)
    }

    fn read_registers(&self, cells: &mut [u64]) -> bool {
        self.cpu.copy_registers(cells);
        true
    }

    fn current_pc(&self) -> u64 {
        u64::from(self.cpu.regs[15])
    }

    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        self.cpu.regs[15] = pc as u32;
        Ok(())
    }

    fn wake(&mut self) {
        self.cpu.wake();
    }

    fn translate_addr(&mut self, vaddr: u64, access: MemAccess) -> Result<u64> {
        self.sync_mmu();
        let access = match access {
            MemAccess::Read => MemoryAccessKind::Read,
            MemAccess::Write => MemoryAccessKind::Write,
            MemAccess::Exec => MemoryAccessKind::Fetch,
        };
        let va = u32::try_from(vaddr)
            .map_err(|_| Error::GuestAccess(GuestMemoryFault::unmapped(vaddr, 0, access)))?;
        match self.bridge.translate(va, access) {
            Ok(pa) => Ok(u64::from(pa)),
            Err(_) => Err(self.take_fault(va, access)),
        }
    }

    fn get_state(&self) -> Result<CpuState> {
        Ok(public_state(&self.cpu))
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let CpuState::Aarch32(state) = state else {
            return Err(Error::Emulator(
                "expected aarch32 state for aarch32 vCPU".to_string(),
            ));
        };
        apply_public_state(&mut self.cpu, state);
        Ok(())
    }

    fn get_emulator_state(&self) -> Option<rax_state::x86_64::emulator::EmulatorState> {
        self.cpu
            .is_halted
            .then(|| rax_state::x86_64::emulator::EmulatorState {
                halted: true,
                ..Default::default()
            })
    }

    fn set_emulator_state(
        &mut self,
        state: &rax_state::x86_64::emulator::EmulatorState,
    ) -> Result<()> {
        self.cpu.restore_public_halt(state.halted);
        // The legacy projection cannot transfer exclusive reservations.
        self.excl = ExclusiveMonitor::default();
        self.bridge.exclusive.clear();
        Ok(())
    }

    fn complete_io_in(&mut self, _data: &[u8]) {}

    fn id(&self) -> u32 {
        self.id
    }

    fn instruction_count(&self) -> u64 {
        self.insn_count
    }

    fn exception_entries(&self) -> u64 {
        self.exception_entries
    }

    fn aarch32_core_profile(&self) -> Option<crate::aarch32::profile::Aarch32CoreProfile> {
        Some(self.cpu.core_profile())
    }

    fn set_aarch32_core_profile(
        &mut self,
        profile: crate::aarch32::profile::Aarch32CoreProfile,
    ) -> Result<()> {
        if !profile.has_thumb1() && self.cpu.cpsr.t {
            return Err(Error::InvalidConfig(
                "ARMv4 profile does not support Thumb execution state".into(),
            ));
        }
        self.configure_core_profile(profile);
        Ok(())
    }

    fn aarch32_prev6_ext(
        &self,
    ) -> Option<(
        crate::aarch32::execute::jazelle::JazelleState,
        crate::aarch32::execute::xscale::XscaleState,
    )> {
        Some((self.cpu.jazelle, self.cpu.xscale))
    }

    fn set_aarch32_prev6_ext(
        &mut self,
        jazelle: crate::aarch32::execute::jazelle::JazelleState,
        xscale: crate::aarch32::execute::xscale::XscaleState,
    ) -> Result<()> {
        self.cpu.jazelle = jazelle;
        self.cpu.xscale = xscale;
        Ok(())
    }
}

#[cfg(test)]
mod tests;

/// Check the guest architecture and processor mode against the target CPU.
pub fn validate_platform_checkpoint_state(cpu: &Armv7Cpu, state: &CpuState) -> Result<()> {
    let CpuState::Aarch32(state) = state else {
        return Err(Error::InvalidConfig(
            "checkpoint CPU kind does not match target vCPU".into(),
        ));
    };
    cpu.validate_configured_mode((state.regs.cpsr & 31) as u8)
}

/// Restore the visible register bank after validating the processor mode.
pub fn apply_public_registers(cpu: &mut Armv7Cpu, state: &Aarch32CpuState) {
    // Apply the mode first so the banked SP/LR/SPSR land in it.
    let cpsr = Psr::from_u32(state.regs.cpsr);
    if let Some(mode) = ProcessorMode::from_bits(cpsr.mode) {
        cpu.change_mode(mode);
    }
    cpu.cpsr = cpsr;
    cpu.regs[..13].copy_from_slice(&state.regs.r);
    cpu.regs[13] = state.regs.sp;
    cpu.regs[14] = state.regs.lr;
    cpu.regs[15] = state.regs.pc;
    if let Some(spsr) = cpu.get_current_spsr_mut() {
        *spsr = Psr::from_u32(state.regs.spsr);
    }
    cpu.vfp.fpscr = Fpscr::from_bits(state.regs.fpscr);
    for i in 0..32 {
        cpu.vfp.write_s_bits(i as u8, state.regs.s[i]);
    }
    for i in 0..16 {
        cpu.vfp.write_d_bits((16 + i) as u8, state.regs.d_high[i]);
    }
}

/// Restore the public register bank and CP15 state for a validated checkpoint.
pub fn apply_public_state(cpu: &mut Armv7Cpu, state: &Aarch32CpuState) {
    apply_public_registers(cpu, state);
    let s = &state.sregs;
    let cp = &mut cpu.cp15;
    cp.sctlr = crate::aarch32::system::cp15::Sctlr::from_bits(s.sctlr);
    cp.ttbr0 = u64::from(s.ttbr0);
    cp.ttbr1 = u64::from(s.ttbr1);
    cp.ttbcr = s.ttbcr;
    cp.dacr = s.dacr;
    cp.dfsr = s.dfsr;
    cp.ifsr = s.ifsr;
    cp.dfar = s.dfar;
    cp.ifar = s.ifar;
    cp.contextidr = s.contextidr;
}

/// Project the current register bank and CP15 state into a public snapshot.
pub fn public_state(cpu: &Armv7Cpu) -> CpuState {
    let mut regs = Aarch32Registers::default();
    regs.r.copy_from_slice(&cpu.regs[..13]);
    regs.sp = cpu.regs[13];
    regs.lr = cpu.regs[14];
    regs.pc = cpu.regs[15];
    regs.cpsr = cpu.cpsr.to_u32();
    regs.spsr = cpu.get_current_spsr().map_or(0, |spsr| spsr.to_u32());
    let vfp = &cpu.vfp;
    regs.fpscr = vfp.fpscr.bits();
    for i in 0..32 {
        regs.s[i] = vfp.read_s_bits(i as u8);
    }
    for i in 0..16 {
        regs.d_high[i] = vfp.read_d_bits((16 + i) as u8);
    }
    let cp = &cpu.cp15;
    let sregs = Aarch32SystemRegisters {
        sctlr: cp.sctlr.bits(),
        ttbr0: cp.ttbr0 as u32,
        ttbr1: cp.ttbr1 as u32,
        ttbcr: cp.ttbcr,
        dacr: cp.dacr,
        dfsr: cp.dfsr,
        ifsr: cp.ifsr,
        dfar: cp.dfar,
        ifar: cp.ifar,
        // The exception base follows SCTLR.V; there is no separate VBAR.
        vbar: cp.sctlr.vector_base(),
        contextidr: cp.contextidr,
        ..Default::default()
    };
    CpuState::Aarch32(Aarch32CpuState { regs, sregs })
}

#[cfg(test)]
mod short_vector_tests;

#[cfg(test)]
mod fp_trap_tests;
