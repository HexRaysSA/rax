//! C API storage/state adapter for the shared AArch32 user-mode executor.
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicBool, Ordering},
};

use rax_engine::error::{Error, GuestMemoryFault, MemoryAccessKind, MemoryFaultKind, Result};
use rax_engine::isa::arm::instructions::ExclusiveMonitor;
use rax_engine::isa::arm::vfp::Fpscr;
use rax_engine::isa::arm::{ProcessorMode, Psr};
use rax_engine::user::cpu::arm::{A32AddressSpace, A32Exit, A32Steps, A32UserCpu};
use rax_engine::vm::memory::reservations::{self, MemoryDomain, Monitor};
use rax_engine::vm::memory::{
    FlatTranslation, atomic_ram,
    vm::{Bytes, GuestAddress, GuestMemory, GuestMemoryError, GuestMemoryMmap},
};
use rax_engine::vm::sync::{VcpuKick, kick_bits};
use rax_engine::vm::vcpu::{
    Aarch32Registers, CpuState, MemAccess, MemRecord, MemWatch, StopRanges, VCpu, VcpuExit,
};

use super::ArmUserState;
use crate::user::{RAX_SYSCALL_INSN_SVC, RegionTranslation};
use crate::vcpu::UserTrap;

#[derive(Clone, Debug)]
struct RegionMemory {
    mem: Arc<GuestMemoryMmap>,
    translation: Arc<RegionTranslation>,
    recorder: Arc<Recorder>,
}

/// The lengths of the instruction fetches of the interpreter. The compiler reads
/// whole pages, and single bytes to look up a page.
const FETCH_LENGTHS: [usize; 2] = [2, 4];

/// The request that ends a run behind a watched access.
const WATCHED_ACCESS: u32 = kick_bits::DEBUG;

#[derive(Debug, Default)]
struct Recorder {
    enabled: AtomicBool,
    /// The accesses to record, or all of them without a watch.
    watch: Mutex<Option<Arc<MemWatch>>>,
    /// Called when an access in the watch has been recorded.
    kick: OnceLock<Arc<VcpuKick>>,
    records: Mutex<Vec<MemRecord>>,
}

impl Recorder {
    fn watch(&self) -> Option<Arc<MemWatch>> {
        self.watch.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether an access of the kind `access` in the page at `page` can have to
    /// be recorded.
    fn observes_page(&self, page: u64, access: MemoryAccessKind) -> bool {
        self.enabled.load(Ordering::Relaxed)
            && self.watch().is_none_or(|watch| match access {
                MemoryAccessKind::Fetch => watch.has_fetches_in_page(page),
                MemoryAccessKind::Read | MemoryAccessKind::Write => watch.has_data_in_page(page),
            })
    }

    fn record(&self, address: u64, bytes: &[u8], access: MemoryAccessKind) {
        if !self.enabled.load(Ordering::Relaxed) {
            return;
        }
        let mut value = [0; 8];
        let count = bytes.len().min(value.len());
        value[..count].copy_from_slice(&bytes[..count]);
        let access = match access {
            MemoryAccessKind::Read => MemAccess::Read,
            MemoryAccessKind::Write => MemAccess::Write,
            MemoryAccessKind::Fetch if !FETCH_LENGTHS.contains(&bytes.len()) => return,
            MemoryAccessKind::Fetch => MemAccess::Exec,
        };
        if let Some(watch) = self.watch() {
            if !watch.records(access, address) {
                return;
            }
            if let Some(kick) = self.kick.get() {
                kick.raise(WATCHED_ACCESS);
            }
        }
        self.records
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(MemRecord {
                access,
                addr: address,
                size: bytes.len() as u8,
                value: if access == MemAccess::Exec {
                    0
                } else {
                    u64::from_le_bytes(value)
                },
                // This backend does not track the accessing instruction address.
                rip: 0,
            });
    }
}

impl RegionMemory {
    /// Validate every page before writing any byte. O(pages) time and space.
    fn spans(
        &self,
        address: u64,
        size: usize,
        access: MemoryAccessKind,
    ) -> std::result::Result<Vec<(u64, usize, usize)>, GuestMemoryFault> {
        let end = address
            .checked_add(size as u64)
            .filter(|end| *end <= 1u64 << 32)
            .ok_or_else(|| GuestMemoryFault::unmapped(address, size, access))?;
        let mut spans = Vec::new();
        let mut at = address;
        while at < end {
            let pa = self.translation.translate(at, access)?;
            let n = ((4096 - (at & 4095)).min(end - at)) as usize;
            if !self.mem.check_range(GuestAddress(pa), n) {
                return Err(GuestMemoryFault::unmapped(at, n, access));
            }
            spans.push((pa, (at - address) as usize, n));
            at += n as u64;
        }
        Ok(spans)
    }

    fn load(
        &self,
        address: u64,
        bytes: &mut [u8],
        access: MemoryAccessKind,
    ) -> std::result::Result<(), GuestMemoryFault> {
        for (pa, offset, n) in self.spans(address, bytes.len(), access)? {
            self.mem
                .read_slice(&mut bytes[offset..offset + n], GuestAddress(pa))
                .map_err(|_| GuestMemoryFault::unmapped(address + offset as u64, n, access))?;
        }
        self.recorder.record(address, bytes, access);
        Ok(())
    }

    /// Stores through `write`, which gets physical addresses, unless a page
    /// refuses the access.
    fn store(
        &self,
        address: u64,
        bytes: &[u8],
        write: impl Fn(u64, &[u8]) -> std::result::Result<(), GuestMemoryError>,
    ) -> std::result::Result<(), GuestMemoryFault> {
        let access = MemoryAccessKind::Write;
        for (pa, offset, n) in self.spans(address, bytes.len(), access)? {
            write(pa, &bytes[offset..offset + n])
                .map_err(|_| GuestMemoryFault::unmapped(address + offset as u64, n, access))?;
        }
        self.recorder.record(address, bytes, access);
        Ok(())
    }

    /// The host address of the page at `page`, unless the recorder needs the
    /// accesses there.
    fn host_page(&self, page: u64, access: MemoryAccessKind) -> Option<*mut u8> {
        const PAGE_SIZE: usize = 4096;
        if self.recorder.observes_page(page, access) {
            return None;
        }
        // Regions of the engine consist of whole pages.
        let physical = self.translation.translate(page, access).ok()?;
        let memory = self.mem.get_slice(GuestAddress(physical), PAGE_SIZE).ok()?;
        Some(memory.ptr_guard_mut().as_ptr())
    }
}

impl A32AddressSpace for RegionMemory {
    fn a32_jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        if !write {
            return self.host_page(page, MemoryAccessKind::Read);
        }
        // An observer or another CPU of the memory needs every store.
        let is_private = !reservations::write_watches_active()
            && MemoryDomain::for_memory(&self.mem).has_single_monitor();
        if !is_private {
            return None;
        }
        self.host_page(page, MemoryAccessKind::Write)
    }
    // Compiled code needs no report of the stores of other CPUs. It is
    // compared with memory at the start of each run and after each ISB.
    fn a32_direct_store_page(&self, page: u64, monitor: &Monitor) -> Option<*mut u8> {
        let host = self.host_page(page, MemoryAccessKind::Write)?;
        let is_private =
            !reservations::write_watches_active() && monitor.domain().has_single_monitor();
        (is_private || monitor.admits_direct_stores(host as usize)).then_some(host)
    }
    fn a32_is_ram(&self, page: u64, write: bool) -> bool {
        let access = if write {
            MemoryAccessKind::Write
        } else {
            MemoryAccessKind::Read
        };
        self.host_page(page, access).is_some()
    }
    fn a32_store(
        &self,
        address: u64,
        bytes: &[u8],
        monitor: &Monitor,
    ) -> std::result::Result<(), GuestMemoryFault> {
        self.store(address, bytes, |pa, bytes| {
            monitor.write(&self.mem, pa, bytes)
        })
    }
    // Every vCPU of the memory reserves bytes in the same monitors.
    fn a32_physical_memory(&self) -> Option<Arc<GuestMemoryMmap>> {
        Some(self.mem.clone())
    }
    fn a32_translate_pa(
        &self,
        address: u64,
        access: MemoryAccessKind,
    ) -> std::result::Result<Option<u64>, GuestMemoryFault> {
        self.translation.translate(address, access).map(Some)
    }
    fn a32_note_access(&self, address: u64, bytes: &[u8], access: MemoryAccessKind) {
        self.recorder.record(address, bytes, access);
    }
    fn a32_compare_exchange_u32(
        &self,
        address: u64,
        expected: u32,
        desired: u32,
    ) -> std::result::Result<std::result::Result<u32, u32>, GuestMemoryFault> {
        const SIZE: usize = 4;
        let access = MemoryAccessKind::Write;
        let unmapped = GuestMemoryFault::unmapped(address, SIZE, access);
        if address % SIZE as u64 != 0 {
            return Err(GuestMemoryFault {
                kind: MemoryFaultKind::Other,
                ..unmapped
            });
        }
        let physical = self.translation.translate(address, access)?;
        let slice = self
            .mem
            .get_slice(GuestAddress(physical), SIZE)
            .map_err(|_| unmapped)?;
        let host = slice.ptr_guard_mut();
        let domain = MemoryDomain::for_memory(&self.mem);
        let (old, is_stored) =
            domain.with_coherent_host_write(host.as_ptr() as usize, SIZE, || {
                // SAFETY: `slice` holds the mapping and covers `SIZE` bytes.
                // Regions consist of whole pages, so the host address has the
                // alignment of the guest address. All accesses of vCPUs to
                // the memory are atomic.
                unsafe {
                    atomic_ram::atomic_cas_le_ptr(
                        host.as_ptr(),
                        SIZE,
                        u64::from(expected),
                        u64::from(desired),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                }
            });
        let old = old as u32;
        self.recorder
            .record(address, &old.to_le_bytes(), MemoryAccessKind::Read);
        if !is_stored {
            return Ok(Err(old));
        }
        self.recorder
            .record(address, &desired.to_le_bytes(), access);
        Ok(Ok(old))
    }
    fn read(&self, address: u64, bytes: &mut [u8]) -> std::result::Result<(), GuestMemoryFault> {
        self.load(address, bytes, MemoryAccessKind::Read)
    }
    fn fetch(&self, address: u64, bytes: &mut [u8]) -> std::result::Result<(), GuestMemoryFault> {
        self.load(address, bytes, MemoryAccessKind::Fetch)
    }
    fn write(&self, address: u64, bytes: &[u8]) -> std::result::Result<(), GuestMemoryFault> {
        self.store(address, bytes, |pa, bytes| {
            reservations::write(&self.mem, pa, bytes)
        })
    }
}

pub(crate) struct ArmUserVcpu {
    cpu: A32UserCpu<RegionMemory>,
    trap: Option<UserTrap>,
    count: u64,
}

impl ArmUserVcpu {
    pub fn new(
        mem: Arc<GuestMemoryMmap>,
        translation: Arc<RegionTranslation>,
        thumb: bool,
    ) -> Self {
        let mut cpu = A32UserCpu::new(&RegionMemory {
            mem,
            translation,
            recorder: Arc::default(),
        });
        cpu.core_mut().cpsr.t = thumb;
        // The recorder is new, so it has no other kick.
        let _ = cpu.space().recorder.kick.set(cpu.kick().clone());
        Self {
            cpu,
            trap: None,
            count: 0,
        }
    }

    /// Records all accesses, those in `watch`, or none.
    fn observe_memory(&mut self, enabled: bool, watch: Option<Arc<MemWatch>>) {
        let recorder = &self.cpu.space().recorder;
        recorder.enabled.store(enabled, Ordering::Relaxed);
        *recorder.watch.lock().unwrap_or_else(|e| e.into_inner()) = watch;
        if !enabled {
            let mut records = recorder.records.lock().unwrap_or_else(|e| e.into_inner());
            records.clear();
        }
        self.cpu.kick().take(WATCHED_ACCESS);
    }

    pub fn take_trap(&mut self) -> Option<UserTrap> {
        self.trap.take()
    }

    pub fn user_state(&self) -> ArmUserState {
        let monitor = self.cpu.exclusive_monitor();
        ArmUserState {
            tpidrurw: self.cpu.core().cp15.tpidrurw,
            tpidruro: self.cpu.core().cp15.tpidruro,
            exclusive_address: monitor.address,
            exclusive_size: if monitor.address.is_some() {
                monitor.size
            } else {
                0
            },
        }
    }

    pub fn set_user_state(&mut self, state: ArmUserState) {
        self.cpu.core_mut().cp15.tpidrurw = state.tpidrurw;
        self.cpu.core_mut().cp15.tpidruro = state.tpidruro;
        self.cpu.set_exclusive_monitor(ExclusiveMonitor {
            address: state.exclusive_address,
            size: state.exclusive_size,
        });
    }
}

impl ArmUserVcpu {
    /// Counts `steps` and translates their last event for the C API. `attempted`
    /// receives the address of the last instruction.
    fn finish(&mut self, steps: A32Steps, attempted: &mut u64) -> Result<Option<VcpuExit>> {
        self.trap = None;
        self.count = self.count.wrapping_add(steps.completed);
        // Every instruction but a system call leaves the PC at itself when it
        // ends the run.
        *attempted = match steps.exit {
            Some(A32Exit::Svc { pc, .. }) => pc,
            _ => self.current_pc(),
        };
        let thumb = self.cpu.thumb();
        match steps.exit {
            None | Some(A32Exit::Yield) => Ok(None),
            Some(A32Exit::Svc { imm, pc }) => {
                self.trap = Some(UserTrap::Syscall {
                    pc,
                    len: if thumb { 2 } else { 4 },
                    insn: RAX_SYSCALL_INSN_SVC,
                    imm,
                });
                Ok(Some(VcpuExit::SystemCall))
            }
            Some(A32Exit::Bkpt { imm, pc }) => {
                // ESR_EL1.EC=0x38: BKPT in AArch32; ISS[15:0] is the comment.
                self.trap = Some(UserTrap::Exception {
                    vector: 0x38,
                    pc,
                    return_pc: pc,
                    syndrome: Some(u64::from(imm)),
                    software: true,
                    undefined: false,
                });
                Ok(Some(VcpuExit::Exception(0x38)))
            }
            Some(A32Exit::FloatingPoint { pc, exceptions }) => {
                self.trap = Some(UserTrap::Exception {
                    vector: 0x28,
                    pc,
                    return_pc: pc,
                    syndrome: Some((1 << 23) | u64::from(exceptions)),
                    software: false,
                    undefined: false,
                });
                Ok(Some(VcpuExit::Exception(0x28)))
            }
            Some(A32Exit::Undefined { pc, reason, .. }) => {
                self.trap = Some(UserTrap::Exception {
                    vector: 0,
                    pc,
                    return_pc: pc,
                    syndrome: Some(0),
                    software: false,
                    undefined: true,
                });
                Err(Error::InvalidInstruction {
                    pc,
                    diagnosis: reason,
                })
            }
            Some(A32Exit::Fault(fault)) => Err(Error::GuestAccess(GuestMemoryFault {
                address: fault.addr,
                size: 0,
                access: fault.access,
                kind: match fault.kind {
                    rax_engine::user::cpu::AccessFaultKind::Unmapped => MemoryFaultKind::Unmapped,
                    rax_engine::user::cpu::AccessFaultKind::Permission => {
                        MemoryFaultKind::Permission
                    }
                    _ => MemoryFaultKind::Other,
                },
            })),
            Some(A32Exit::Internal(message)) => Err(Error::Emulator(message)),
        }
    }
}

impl VCpu for ArmUserVcpu {
    fn run(&mut self) -> Result<VcpuExit> {
        loop {
            if let Some(exit) = self.step_insn()? {
                return Ok(exit);
            }
        }
    }
    fn supports_stepping(&self) -> bool {
        true
    }
    fn kick_handle(&self) -> Option<Arc<VcpuKick>> {
        Some(self.cpu.kick().clone())
    }
    fn supports_mem_hooks(&self) -> bool {
        true
    }
    // Native code asks for its host addresses again in each run.
    fn set_mem_recording(&mut self, on: bool) {
        self.observe_memory(on, None);
    }
    fn set_mem_watch(&mut self, watch: &Arc<MemWatch>) -> bool {
        self.observe_memory(true, Some(watch.clone()));
        true
    }
    fn drain_mem_records(&mut self, out: &mut Vec<MemRecord>) {
        let recorder = &self.cpu.space().recorder;
        out.append(&mut recorder.records.lock().unwrap_or_else(|e| e.into_inner()));
        self.cpu.kick().take(WATCHED_ACCESS);
    }
    fn current_pc(&self) -> u64 {
        u64::from(self.cpu.core().regs[15])
    }
    fn set_current_pc(&mut self, pc: u64) -> Result<()> {
        let pc = u32::try_from(pc)
            .map_err(|_| Error::InvalidConfig("AArch32 PC exceeds 32 bits".into()))?;
        let mask = if self.cpu.thumb() { !1 } else { !3 };
        self.cpu.core_mut().regs[15] = pc & mask;
        Ok(())
    }
    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        self.step_insns(1, None, &mut 0)
    }
    fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) -> bool {
        self.cpu.set_stop_ranges(stops);
        true
    }
    fn step_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        let steps = self.cpu.step_instructions(budget, until);
        self.finish(steps, attempted)
    }
    fn continue_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        let steps = self.cpu.continue_instructions(budget, until);
        self.finish(steps, attempted)
    }
    fn translate_addr(&mut self, address: u64, access: MemAccess) -> Result<u64> {
        let access = match access {
            MemAccess::Read => MemoryAccessKind::Read,
            MemAccess::Write => MemoryAccessKind::Write,
            MemAccess::Exec => MemoryAccessKind::Fetch,
        };
        if address > u32::MAX as u64 {
            return Err(Error::GuestAccess(GuestMemoryFault::unmapped(
                address, 0, access,
            )));
        }
        self.cpu
            .space()
            .translation
            .translate(address, access)
            .map_err(Error::GuestAccess)
    }
    fn get_state(&self) -> Result<CpuState> {
        let core = self.cpu.core();
        let mut regs = Aarch32Registers::default();
        regs.r.copy_from_slice(&core.regs[..13]);
        regs.sp = core.regs[13];
        regs.lr = core.regs[14];
        regs.pc = core.regs[15];
        regs.cpsr = core.cpsr.to_u32();
        regs.fpscr = core.vfp.fpscr.bits();
        for i in 0..32 {
            regs.s[i] = core.vfp.read_s_bits(i as u8);
        }
        for i in 0..16 {
            regs.d_high[i] = core.vfp.read_d_bits((16 + i) as u8);
        }
        Ok(CpuState::aarch32(regs, Default::default()))
    }
    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        let CpuState::Aarch32(state) = state else {
            return Err(Error::InvalidConfig("expected AArch32 user state".into()));
        };
        let core = self.cpu.core_mut();
        core.regs[..13].copy_from_slice(&state.regs.r);
        core.regs[13] = state.regs.sp;
        core.regs[14] = state.regs.lr;
        core.regs[15] = state.regs.pc;
        core.cpsr = Psr::from_u32(state.regs.cpsr);
        core.cpsr.mode = ProcessorMode::User as u8;
        core.cpsr.e = false;
        core.cpsr.a = false;
        core.cpsr.i = false;
        core.cpsr.f = false;
        core.vfp.fpscr = Fpscr::from_bits(state.regs.fpscr);
        for i in 0..32 {
            core.vfp.write_s_bits(i as u8, state.regs.s[i]);
        }
        for i in 0..16 {
            core.vfp.write_d_bits((16 + i) as u8, state.regs.d_high[i]);
        }
        self.trap = None;
        Ok(())
    }
    fn complete_io_in(&mut self, _data: &[u8]) {}
    fn id(&self) -> u32 {
        0
    }
    fn instruction_count(&self) -> u64 {
        self.count
    }
    fn aarch32_core_profile(
        &self,
    ) -> Option<rax_engine::isa::arm::aarch32::profile::Aarch32CoreProfile> {
        Some(self.cpu.core().core_profile())
    }
    fn set_aarch32_core_profile(
        &mut self,
        profile: rax_engine::isa::arm::aarch32::profile::Aarch32CoreProfile,
    ) -> Result<()> {
        if !profile.has_thumb1() && self.cpu.thumb() {
            return Err(Error::InvalidConfig(
                "ARMv4 profile does not support Thumb execution state".into(),
            ));
        }
        self.cpu.configure_core_profile(profile);
        Ok(())
    }
    fn aarch32_prev6_ext(
        &self,
    ) -> Option<(
        rax_engine::isa::arm::aarch32::jazelle::JazelleState,
        rax_engine::isa::arm::aarch32::xscale::XscaleState,
    )> {
        let core = self.cpu.core();
        Some((core.jazelle, core.xscale))
    }
    fn set_aarch32_prev6_ext(
        &mut self,
        jazelle: rax_engine::isa::arm::aarch32::jazelle::JazelleState,
        xscale: rax_engine::isa::arm::aarch32::xscale::XscaleState,
    ) -> Result<()> {
        let core = self.cpu.core_mut();
        core.jazelle = jazelle;
        core.xscale = xscale;
        Ok(())
    }
}

#[cfg(test)]
mod fp_trap_tests;
#[cfg(test)]
mod native_tests;
