//! The blocks that enter the copies of a loop of an AArch64 guest.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::SmirBlock;
use crate::ir::types::{BlockId, OpWidth, VReg};
use crate::lower::LowerError;
use crate::optimize::page_loops::{Role, Stream};

use super::super::Aarch64Lowerer;
use super::super::loop_edges::{BUDGET, RETIRED};
use super::pin_slot;
use super::stream_guard::{
    GuardRegisters, ITERATIONS_AFTER_MISS, ITERATIONS_AFTER_UNUSED, MOST_ITERATIONS, StreamGuard,
    ceil_log2, outlasts_guard,
};

/// Whether the first iterations use the slow copy.
pub(super) const ENTERS_SLOWLY: bool = false;
/// These iterations, less one.
const FIRST_ITERATIONS: u32 = 2;

/// The way from a guard to the slow copy.
pub(super) struct GuardLeave {
    /// Branches to it, each with a register that is not 0 then.
    sites: Vec<(usize, u8)>,
    /// The count for the slow copy.
    iterations: u32,
    slow: BlockId,
}

/// A branch of the current guard to the slow copy.
pub(super) struct GuardFailure {
    /// The count for the slow copy.
    iterations: u32,
    site: usize,
    register: u8,
}

impl StreamGuard for Aarch64Lowerer {
    fn lowerer(&mut self) -> &mut Aarch64Lowerer {
        self
    }

    fn emit_term(&mut self, register: VReg, scratch: u8) -> Result<u8, LowerError> {
        if let Some(register) = self.host_register(register) {
            return Ok(register);
        }
        self.emit_fetch_stored(scratch, register, 0)?;
        Ok(scratch)
    }

    fn emit_table(&mut self, writes: bool, scratch: u8) -> u8 {
        let table = if writes {
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        } else {
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET
        };
        self.emit_slot_value(table as u32, scratch)
    }

    fn emit_pin(
        &mut self,
        pin: usize,
        stream: &Stream,
        _address: u8,
        distance: u8,
    ) -> Result<(), LowerError> {
        let linked = self.linked.as_ref();
        let register = linked.and_then(|linked| linked.pages.pins[pin]);
        let pinned = match self.pinned_base(stream.base) {
            Some(base) => {
                let pinned = register.unwrap_or(distance);
                self.emit_addsub_reg(pinned, base, distance, false, false, OpWidth::W64)?;
                pinned
            }
            None => {
                if let Some(register) = register {
                    self.emit_mov_reg(register, distance, OpWidth::W64)?;
                }
                distance
            }
        };
        self.emit_state_access(pinned, pin_slot(pin), false);
        Ok(())
    }

    fn emit_pinned_distance(
        &mut self,
        pin: usize,
        stream: &Stream,
        result: u8,
        _scratch: u8,
    ) -> Result<(), LowerError> {
        self.emit_state_access(result, pin_slot(pin), true);
        if let Some(base) = self.pinned_base(stream.base) {
            self.emit_addsub_reg(result, result, base, true, false, OpWidth::W64)?;
        }
        Ok(())
    }

    fn emit_failure(&mut self, register: u8, iterations: u32) {
        let site = self.code.position();
        self.emit(0xb500_0000 | u32::from(register)); // cbnz register, <slow>
        if let Some(linked) = &mut self.linked {
            linked.pages.failures.push(GuardFailure {
                iterations,
                site,
                register,
            });
        }
    }
}

impl Aarch64Lowerer {
    /// Emit the code of a block that enters a copy of a loop. Returns `false` for
    /// another block.
    pub(in super::super) fn lower_page_block(
        &mut self,
        block: &SmirBlock,
    ) -> Result<bool, LowerError> {
        let Some(role) = self.page_role(block.id) else {
            return Ok(false);
        };
        let Some(linked) = &self.linked else {
            return Ok(false);
        };
        let (Some(pages), Some(count)) = (linked.pages.pages.clone(), linked.pages.count) else {
            return Ok(false);
        };
        self.block_offsets.insert(block.id, self.code.position());
        self.block_pc = block.guest_pc;
        let target = match role {
            Role::Enter(index) => {
                self.emit_mov_imm(count, FIRST_ITERATIONS.into(), OpWidth::W64)?;
                pages.loops[index].slow
            }
            Role::Guard(index) => {
                let found = &pages.loops[index];
                self.emit_guard(index, count, &found.streams, found.slow)?;
                found.fast
            }
            Role::Step(_) | Role::Wait(_) => return Ok(false),
        };
        self.emit_branch_placeholder(target);
        Ok(true)
    }

    /// Set the count to the iterations behind the next one in which every stream
    /// stays in its page and that the budget covers, and set the pins.
    fn emit_guard(
        &mut self,
        index: usize,
        count: u8,
        streams: &[Stream],
        slow: BlockId,
    ) -> Result<(), LowerError> {
        let length = self
            .linked
            .as_ref()
            .map_or(1, |linked| linked.pages.lengths[index]);
        let scratches = self.take_scratches(&[], 3, true)?;
        let registers = GuardRegisters {
            count,
            scratches: [0, 1, 2].map(|index| scratches.registers[index]),
        };
        let [first, second, _] = registers.scratches;

        // count = (budget - retired - pass) / length, which is negative if the
        // budget does not cover the pass.
        self.emit_state_access(first, BUDGET, true);
        let retired = self.emit_slot_value(RETIRED, second);
        self.emit_addsub_reg(count, first, retired, true, false, OpWidth::W64)?;
        let pass = self.longest_pass().unwrap_or(0) as i64;
        self.emit_addsub_imm(count, count, pass, true, false, OpWidth::W64)?;
        self.emit_arithmetic_shift(count, count, ceil_log2(length))?;
        if outlasts_guard(streams) {
            self.emit_mov_imm(first, MOST_ITERATIONS.into(), OpWidth::W64)?;
            self.emit_minimum(count, first)?;
        }

        for (pin, stream) in streams.iter().enumerate() {
            self.emit_stream_guard(pin, stream, registers)?;
        }
        self.emit_bitfield(first, count, 0b10, 63, 63, OpWidth::W64)?; // lsr #63
        self.emit_failure(first, ITERATIONS_AFTER_MISS);
        self.release_scratches(&scratches);

        let Some(linked) = &mut self.linked else {
            return Ok(());
        };
        let failures = std::mem::take(&mut linked.pages.failures);
        for iterations in [
            ITERATIONS_AFTER_MISS,
            ITERATIONS_AFTER_UNUSED,
            MOST_ITERATIONS,
        ] {
            let sites: Vec<(usize, u8)> = failures
                .iter()
                .filter(|failure| failure.iterations == iterations)
                .map(|failure| (failure.site, failure.register))
                .collect();
            if !sites.is_empty() {
                linked.pages.guards.push(GuardLeave {
                    sites,
                    iterations,
                    slow,
                });
            }
        }
        Ok(())
    }

    pub(super) fn emit_guard_leave(
        &mut self,
        count: u8,
        leave: GuardLeave,
    ) -> Result<(), LowerError> {
        for (site, register) in leave.sites {
            self.patch_compare_branch_to_current(site, register, true)?;
        }
        self.emit_mov_imm(count, leave.iterations.into(), OpWidth::W64)?;
        self.emit_branch_placeholder(leave.slow);
        Ok(())
    }
}
