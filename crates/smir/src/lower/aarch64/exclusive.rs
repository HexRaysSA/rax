//! Exclusive accesses to pages that the inline fast TLB maps.
//!
//! The exclusive monitor of the host does not survive the runtime, which the code
//! between a guest's load-exclusive and its store-exclusive may call. The load
//! therefore records its address and value in an [`A64ExclusiveMonitor`], and
//! the store replaces that value in one atomic operation of the host. A changed
//! value fails the store.
//!
//! A store of the same value has to fail it too, if another CPU can execute one.
//! Code for a CPU with peers, see [`Aarch64Lowerer::set_host_monitor`], uses the
//! monitor of the host instead. The record then has the address and the size,
//! which the runtime changes when it executes in between. The load requires a
//! translation for stores as well: a page with a reservation in the memory system
//! has none, because a store to it has to clear that reservation.
//!
//! Whether a store of the same CPU clears the monitor is IMPLEMENTATION DEFINED.
//! Everything else takes the slow path, where the CPU executes the instruction
//! with the monitor of the memory system: no record, an armed monitor in the
//! memory system, a TLB miss, and a store that does not match the record.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::exclusive_monitor::A64ExclusiveMonitor;
use crate::ir::ops::ArmHostAccess;
use crate::ir::types::{Address, ArchReg, ArmReg, OpWidth, VReg};
use crate::lower::LowerError;

use super::fast_tlb::{FastTlbAccess, FastTlbProbe, SlowBranchKind};
use super::host::InterpretedAccess;
use super::{A64_STATE_REG, Aarch64Lowerer};

/// XZR as the register that a store reads.
const ZERO: u8 = 31;
const DMB_ISHLD: u32 = 0xd503_39bf;

/// The guest register in the field of `host` at `shift`.
fn register(host: u32, shift: u32) -> VReg {
    match host >> shift & 31 {
        31 => VReg::Imm(0),
        number => VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
    }
}

/// Whether `host` is LDXP or STXP of 32-bit registers.
fn is_pair_of_words(host: u32) -> bool {
    host >> 30 == 2 && host >> 21 & 1 != 0
}

/// Whether the access has acquire or release semantics.
fn is_ordered(host: u32) -> bool {
    host >> 15 & 1 != 0
}

impl Aarch64Lowerer {
    /// Execute the exclusive accesses of a CPU with peers with the exclusive
    /// monitor of the host.
    pub fn set_host_monitor(&mut self, enable: bool) {
        self.host_monitor = enable;
    }

    /// Emit the exclusive load or store `access` of `bytes` bytes, which
    /// `interpreted` describes for the slow path. Keeps NZCV.
    pub(super) fn lower_exclusive_access(
        &mut self,
        guest_pc: u64,
        access: &ArmHostAccess,
        bytes: u32,
        interpreted: InterpretedAccess,
    ) -> Result<(), LowerError> {
        let Address::Direct(base) = access.address else {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 exclusive access to {:?}", access.address),
            });
        };
        let operands: Vec<VReg> = access
            .general_fields()
            .flat_map(|field| field.registers(access.host))
            .collect();
        let start = self.code.position();
        let table = if self.host_monitor {
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        } else {
            Self::host_access_table(access)
        };
        let address = &access.address;
        let mut probe =
            self.emit_fast_tlb_probe_in(guest_pc, table, address, &operands, bytes, true)?;
        let interpreted = match (self.host_monitor, access.stores()) {
            (false, _) => interpreted.retried_at(start, &probe),
            (true, false) => interpreted.repeatable_at(start),
            // The runtime loses the monitor of the host.
            (true, true) => interpreted,
        };
        if !access.stores() {
            self.emit_exclusive_load(access.host, base, bytes, &mut probe)?;
        } else {
            let mut avoid = self.physical_registers(operands.into_iter().chain([base]));
            avoid.extend(&probe.scratches.registers);
            self.emit_exclusive_store(access.host, base, bytes, &avoid, &mut probe)?;
        }
        let access_after_miss = FastTlbAccess::Host(interpreted);
        self.finish_fast_tlb_access(guest_pc, &access.address, probe, access_after_miss);
        Ok(())
    }

    /// Load or store a field of the record whose address is in `monitor`.
    fn emit_monitor_field(&mut self, register: u8, monitor: u8, offset: i32, load: bool) {
        self.emit_ldst_unsigned(register, monitor, 3, u32::from(load), offset as u32 / 8);
    }

    /// Load the address of the record, or 0 without one.
    fn emit_monitor_address(&mut self, monitor: u8) {
        let pointer = Aarch64GuestRegs::EXCLUSIVE_MONITOR_PTR_OFFSET as u32 / 8;
        self.emit_ldst_unsigned(monitor, A64_STATE_REG, 3, 0b01, pointer);
    }

    /// Branch to the slow path if `monitor` holds no address.
    fn emit_leave_if_zero(&mut self, monitor: u8, sites: &mut Vec<(usize, SlowBranchKind)>) {
        sites.push((self.code.position(), SlowBranchKind::Cbz(monitor)));
        self.emit(0xb400_0000 | u32::from(monitor)); // cbz monitor, <slow>
    }

    /// Branch to the slow path unless `value` is 0.
    fn emit_leave_unless_zero(&mut self, value: u8, sites: &mut Vec<(usize, SlowBranchKind)>) {
        sites.push((self.code.position(), SlowBranchKind::Cbnz(value)));
        self.emit(0xb500_0000 | u32::from(value)); // cbnz value, <slow>
    }

    fn emit_exclusive_load(
        &mut self,
        host: u32,
        base: VReg,
        bytes: u32,
        probe: &mut FastTlbProbe,
    ) -> Result<(), LowerError> {
        let [monitor, value] = probe.free();
        let host_addr = probe.host_addr();
        let stack_bytes = probe.stack_bytes();
        self.emit_monitor_address(monitor);
        self.emit_leave_if_zero(monitor, &mut probe.branch_sites);
        self.emit_monitor_field(value, monitor, A64ExclusiveMonitor::IN_MEMORY_OFFSET, true);
        self.emit_leave_unless_zero(value, &mut probe.branch_sites);

        // The load may overwrite its base register.
        let address = self.emit_stored_register(value, base, stack_bytes)?;
        self.emit_monitor_field(address, monitor, A64ExclusiveMonitor::ADDRESS_OFFSET, false);
        if self.host_monitor {
            self.emit_mov_imm(value, i64::from(bytes), OpWidth::W64)?;
            self.emit_monitor_field(value, monitor, A64ExclusiveMonitor::SIZE_OFFSET, false);
        }

        // A pair of words is one doubleword.
        let is_pair = bytes == 16;
        let destinations = [register(host, 0), register(host, 10)];
        let (destinations, words) = match (is_pair_of_words(host), is_pair) {
            (true, _) => (&destinations[..0], &destinations[..]),
            (_, true) => (&destinations[..], &destinations[..0]),
            _ => (&destinations[..1], &destinations[..0]),
        };
        // Nothing uses the host address after the load.
        let scratches = if is_pair {
            [host_addr, value]
        } else {
            [value, value]
        };
        let mut loaded = scratches;
        for (loaded, &destination) in loaded.iter_mut().zip(destinations) {
            *loaded = self.host_register(destination).unwrap_or(*loaded);
        }
        let [first, second] = loaded;
        let record = A64ExclusiveMonitor::VALUE_OFFSET as u32 / 8;
        if self.host_monitor {
            let acquire = u32::from(is_ordered(host));
            if is_pair {
                self.emit_ldxp_ordered(first, second, host_addr, acquire);
            } else {
                const LDXRB: u32 = 0x085f_7c00;
                let size = bytes.trailing_zeros() << 30 | acquire << 15;
                self.emit(LDXRB | size | u32::from(host_addr) << 5 | u32::from(first));
            }
        } else if is_pair {
            const LDP: u32 = 0xa940_0000;
            const STP: u32 = 0xa900_0000;
            let pair = |opcode: u32, slot: u32, base: u8| {
                opcode | slot << 15 | u32::from(second) << 10 | u32::from(base) << 5
            };
            self.emit(pair(LDP, 0, host_addr) | u32::from(first));
            if is_ordered(host) {
                self.emit(DMB_ISHLD);
            }
            self.emit(pair(STP, record, monitor) | u32::from(first));
        } else {
            let size = bytes.trailing_zeros();
            if is_ordered(host) {
                const LDARB: u32 = 0x08df_fc00;
                self.emit(LDARB | size << 30 | u32::from(host_addr) << 5 | u32::from(first));
            } else {
                self.emit_ldst_unsigned(first, host_addr, size, 0b01, 0);
            }
            self.emit_ldst_unsigned(first, monitor, 3, 0b00, record);
        }
        for ((&destination, loaded), scratch) in destinations.iter().zip(loaded).zip(scratches) {
            if loaded == scratch && !matches!(destination, VReg::Imm(_)) {
                self.emit_deliver_loaded(loaded, destination, stack_bytes)?;
            }
        }
        for (&destination, low) in words.iter().zip([0, 32]) {
            if !matches!(destination, VReg::Imm(_)) {
                let word = host_addr;
                self.emit_bitfield(word, first, 0b10, low, low + 31, OpWidth::W64)?; // ubfx
                self.emit_deliver_loaded(word, destination, stack_bytes)?;
            }
        }
        if self.host_monitor {
            return Ok(());
        }
        self.emit_mov_imm(value, i64::from(bytes), OpWidth::W64)?;
        self.emit_monitor_field(value, monitor, A64ExclusiveMonitor::SIZE_OFFSET, false);
        Ok(())
    }

    /// `avoid` contains the operands and the scratch registers of `probe`.
    fn emit_exclusive_store(
        &mut self,
        host: u32,
        base: VReg,
        bytes: u32,
        avoid: &[u8],
        probe: &mut FastTlbProbe,
    ) -> Result<(), LowerError> {
        let [monitor, value] = probe.free();
        let stack_bytes = probe.stack_bytes();
        let differ = |this: &mut Self, other: u8| {
            this.emit_logic_reg_n(value, value, other, 0b10, false, OpWidth::W64) // eor
        };
        self.emit_monitor_address(monitor);
        self.emit_leave_if_zero(monitor, &mut probe.branch_sites);
        self.emit_monitor_field(value, monitor, A64ExclusiveMonitor::SIZE_OFFSET, true);
        self.emit_addsub_imm(value, value, i64::from(bytes), true, false, OpWidth::W64)?;
        self.emit_leave_unless_zero(value, &mut probe.branch_sites);
        if let Some(address) = self.host_register(base) {
            self.emit_monitor_field(value, monitor, A64ExclusiveMonitor::ADDRESS_OFFSET, true);
            differ(self, address)?;
        } else {
            self.emit_fetch_stored(value, base, stack_bytes)?;
            self.emit_monitor_field(monitor, monitor, A64ExclusiveMonitor::ADDRESS_OFFSET, true);
            differ(self, monitor)?;
            self.emit_monitor_address(monitor);
        }
        self.emit_leave_unless_zero(value, &mut probe.branch_sites);

        if self.host_monitor {
            self.emit_store_if_exclusive(host, bytes, avoid, probe)?;
        } else {
            if bytes == 16 {
                self.emit_replace_pair(host, avoid, probe)?;
            } else {
                self.emit_replace_single(host, bytes, avoid, probe)?;
            }
            // The status is 1 unless the memory had the recorded value.
            // neg monitor, value; orr value, value, monitor; lsr value, value, #63
            self.emit_addsub_reg(monitor, ZERO, value, true, false, OpWidth::W64)?;
            self.emit_logic_reg_n(value, value, monitor, 0b01, false, OpWidth::W64)?;
            self.emit_bitfield(value, value, 0b10, 63, 63, OpWidth::W64)?;
        }
        match register(host, 16) {
            VReg::Imm(_) => Ok(()),
            status => self.emit_deliver_loaded(value, status, stack_bytes),
        }
    }

    /// Store with the monitor of the host. The second free register of `probe`
    /// receives the status. After a number of failures without a success, the
    /// next load-exclusive arms the monitor of the memory system.
    fn emit_store_if_exclusive(
        &mut self,
        host: u32,
        bytes: u32,
        avoid: &[u8],
        probe: &FastTlbProbe,
    ) -> Result<(), LowerError> {
        let [monitor, status] = probe.free();
        let host_addr = probe.host_addr();
        self.emit_monitor_field(ZERO, monitor, A64ExclusiveMonitor::SIZE_OFFSET, false);
        let (sources, extra) = self.emit_exclusive_sources(host, bytes, avoid, probe)?;
        let release = u32::from(is_ordered(host));
        if let [first, second] = sources[..] {
            self.emit_stxp_ordered(status, first, second, host_addr, release);
        } else {
            const STXRB: u32 = 0x0800_7c00;
            self.emit(
                STXRB
                    | bytes.trailing_zeros() << 30
                    | u32::from(status) << 16
                    | release << 15
                    | u32::from(host_addr) << 5
                    | u32::from(sources[0]),
            );
        }
        self.release_scratches(&extra);

        let stored = self.code.position();
        self.emit(0xb400_0000 | u32::from(status)); // cbz status, <stored>
        // Nothing uses the host address after the store.
        let failures = host_addr;
        self.emit_monitor_field(
            failures,
            monitor,
            A64ExclusiveMonitor::FAILURES_OFFSET,
            true,
        );
        self.emit_addsub_imm(failures, failures, 1, false, false, OpWidth::W64)?;
        self.emit_monitor_field(
            failures,
            monitor,
            A64ExclusiveMonitor::FAILURES_OFFSET,
            false,
        );
        let shift = A64ExclusiveMonitor::FAILURE_LIMIT.trailing_zeros();
        self.emit_bitfield(failures, failures, 0b10, shift, 63, OpWidth::W64)?; // lsr
        self.emit_monitor_field(
            failures,
            monitor,
            A64ExclusiveMonitor::IN_MEMORY_OFFSET,
            false,
        );
        let done = self.code.position();
        self.emit(0x1400_0000); // b <done>
        self.patch_compare_branch_to_current(stored, status, false)?;
        self.emit_monitor_field(ZERO, monitor, A64ExclusiveMonitor::FAILURES_OFFSET, false);
        self.patch_branch_to_current(done)
    }

    /// Replace the recorded value of up to 8 bytes at the host address. The
    /// second free register of `probe` receives 0 if the memory had it.
    fn emit_replace_single(
        &mut self,
        host: u32,
        bytes: u32,
        avoid: &[u8],
        probe: &FastTlbProbe,
    ) -> Result<(), LowerError> {
        let [monitor, value] = probe.free();
        self.emit_monitor_field(value, monitor, A64ExclusiveMonitor::VALUE_OFFSET, true);
        self.emit_monitor_field(ZERO, monitor, A64ExclusiveMonitor::SIZE_OFFSET, false);
        let expected = monitor;
        self.emit_mov_reg(expected, value, OpWidth::W64)?;
        let (sources, extra) = self.emit_exclusive_sources(host, bytes, avoid, probe)?;
        let size = bytes.trailing_zeros();
        let release = u32::from(is_ordered(host));
        const CAS: u32 = 0x08a0_7c00;
        let registers =
            u32::from(value) << 16 | u32::from(probe.host_addr()) << 5 | u32::from(sources[0]);
        self.emit_atomic_word(CAS | size << 30 | release << 15 | registers)?;
        self.release_scratches(&extra);
        self.emit_logic_reg_n(value, value, expected, 0b10, false, OpWidth::W64)
    }

    /// As [`Self::emit_replace_single`] for 16 bytes. No register order suits the
    /// `CASP` of the host, so its own exclusive pair replaces the value.
    fn emit_replace_pair(
        &mut self,
        host: u32,
        avoid: &[u8],
        probe: &FastTlbProbe,
    ) -> Result<(), LowerError> {
        let [monitor, first] = probe.free();
        let host_addr = probe.host_addr();
        let working = self.take_scratches(avoid, 3, true)?;
        let [second, loaded, failed] = [0, 1, 2].map(|index| working.registers[index]);
        let mut avoid = avoid.to_vec();
        avoid.extend(&working.registers);

        // ldp first, second, [monitor, #VALUE_OFFSET]
        let record = A64ExclusiveMonitor::VALUE_OFFSET as u32 / 8;
        let operands = u32::from(second) << 10 | u32::from(monitor) << 5 | u32::from(first);
        self.emit(0xa940_0000 | record << 15 | operands);
        self.emit_monitor_field(ZERO, monitor, A64ExclusiveMonitor::SIZE_OFFSET, false);
        let (sources, extra) = self.emit_exclusive_sources(host, 16, &avoid, probe)?;

        let difference = monitor;
        let again = self.code.position();
        self.emit_ldxp_ordered(difference, loaded, host_addr, 0);
        for (register, expected) in [(difference, first), (loaded, second)] {
            self.emit_logic_reg_n(register, register, expected, 0b10, false, OpWidth::W64)?;
        }
        self.emit_logic_reg_n(difference, difference, loaded, 0b01, false, OpWidth::W64)?;
        let changed = self.code.position();
        self.emit(0xb500_0000 | u32::from(difference)); // cbnz difference, <done>
        let release = u32::from(is_ordered(host));
        self.emit_stxp_ordered(failed, sources[0], sources[1], host_addr, release);
        let imm19 = Self::branch_scaled_imm(self.code.position(), again, 19)?;
        self.emit(0xb500_0000 | imm19 << 5 | u32::from(failed)); // cbnz failed, <again>
        self.patch_compare_branch_to_current(changed, difference, true)?;

        self.release_scratches(&extra);
        self.release_scratches(&working);
        self.emit_mov_reg(first, difference, OpWidth::W64)
    }

    /// The host registers with the values that the store `host` of `bytes` bytes
    /// transfers, one for each doubleword, and the scratch registers among them.
    fn emit_exclusive_sources(
        &mut self,
        host: u32,
        bytes: u32,
        avoid: &[u8],
        probe: &FastTlbProbe,
    ) -> Result<(Vec<u8>, super::linked::Scratches), LowerError> {
        let sources = [register(host, 0), register(host, 10)];
        if is_pair_of_words(host) {
            let words = self.take_scratches(avoid, 2, true)?;
            let [low, high] = [words.registers[0], words.registers[1]];
            for (scratch, source) in [low, high].into_iter().zip(sources) {
                self.emit_fetch_stored(scratch, source, probe.stack_bytes())?;
            }
            // bfi low, high, #32, #32
            self.emit_bitfield(low, high, 0b01, 32, 31, OpWidth::W64)?;
            return Ok((vec![low], words));
        }
        let sources = &sources[..if bytes == 16 { 2 } else { 1 }];
        let held = |this: &Self, source: VReg| match source {
            VReg::Imm(0) => Some(ZERO),
            source => this.host_register(source),
        };
        let missing: Vec<VReg> = sources
            .iter()
            .copied()
            .filter(|&source| held(self, source).is_none())
            .collect();
        let extra = self.take_scratches(avoid, missing.len(), true)?;
        for (&scratch, &source) in extra.registers.iter().zip(&missing) {
            // Its value is in the register file, not on the host stack.
            self.emit_fetch_stored(scratch, source, probe.stack_bytes())?;
        }
        let mut fetched = extra.registers.iter().copied();
        let registers = sources
            .iter()
            .filter_map(|&source| held(self, source).or_else(|| fetched.next()))
            .collect();
        Ok((registers, extra))
    }

    /// Emit `CLREX`. Keeps NZCV.
    pub(super) fn lower_clear_exclusive(&mut self, guest_pc: u64) -> Result<(), LowerError> {
        if self.linked.is_none() || self.mem_helper_addr_width != OpWidth::W64 {
            return self.emit_jit_clear_exclusive();
        }
        let scratches = self.take_scratches(&[], 2, true)?;
        let [monitor, value] = [0, 1].map(|index| scratches.registers[index]);
        let mut sites = Vec::with_capacity(2);
        self.emit_monitor_address(monitor);
        self.emit_leave_if_zero(monitor, &mut sites);
        self.emit_monitor_field(value, monitor, A64ExclusiveMonitor::IN_MEMORY_OFFSET, true);
        self.emit_leave_unless_zero(value, &mut sites);
        self.emit_monitor_field(ZERO, monitor, A64ExclusiveMonitor::SIZE_OFFSET, false);
        let access = FastTlbAccess::ClearExclusive;
        self.finish_inline_access(guest_pc, &Address::Absolute(0), sites, scratches, access);
        Ok(())
    }
}
