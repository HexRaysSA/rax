//! Commands for the caches, the translation buffer with the locks of the
//! hardware, and the hardware threads.
use super::*;

/// Outcome of an instruction that needs a Monitor.
const DENIED: Outcome = Ok(Some(VcpuExit::Exception(decode::SUPERVISOR_PRIVILEGE)));

impl HexagonVcpu {
    /// Any program can invalidate its own instructions.
    pub(super) fn invalidate_address(&mut self, base: u8) -> Outcome {
        let action = self.instruction_invalidation(self.general(base))?;
        self.retire_maintenance(action)
    }

    /// Change a whole cache.
    pub(super) fn maintain(&mut self, action: CacheAction) -> Outcome {
        if self.privileged().is_none() {
            return DENIED;
        }
        self.retire_maintenance(Some(action))
    }

    fn retire_maintenance(&mut self, action: Option<CacheAction>) -> Outcome {
        let mut issued = self.issued();
        if let Some(action) = action {
            self.retire_cache(action);
            issued.starts_global = action.starts_global();
        }
        self.set_pc(self.regs.pc().wrapping_add(4));
        self.retire_as(issued)
    }

    pub(super) fn lock_l2(&mut self, base: u8, predicate: Option<u8>) -> Outcome {
        if self.privileged().is_none() {
            return DENIED;
        }
        let (result, action) = self.l2_by_address(self.general(base), predicate.is_some())?;
        if let Some(predicate) = predicate {
            self.regs.set_predicate(predicate.into(), result);
        }
        self.retire_maintenance(action)
    }

    pub(super) fn access_tags(&mut self, operation: TagOperation<u8>) -> Outcome {
        let index = self.general(operation.index);
        let value = operation.value.map_or(0, |source| self.general(source));
        let Some(hw) = self.privileged() else {
            return DENIED;
        };
        let (result, action) = hw.request_tag(operation.command, index, value);
        if let Some(dst) = operation.dst {
            self.regs.r[usize::from(dst)] = result;
        }
        self.retire_maintenance(action)
    }

    pub(super) fn access_instructions(&mut self, operation: IcacheOperation<u8>) -> Outcome {
        let index = self.general(operation.index);
        let value = operation.value.map_or(0, |source| self.general(source));
        let Some(hw) = self.privileged() else {
            return DENIED;
        };
        let (result, action) = hw.request_icache(operation.command, index, value);
        if let Some(dst) = operation.dst {
            self.regs.r[usize::from(dst)] = result;
        }
        self.retire_maintenance(action)
    }

    pub(super) fn access_translations(&mut self, operation: TlbOperation<u8>) -> Outcome {
        let (argument, entry) = operation.inputs(|source| self.general(source));
        let Some(hw) = self.privileged() else {
            return DENIED;
        };
        if hw.queue_lock(operation.command) {
            // The packet runs again when this thread gets the lock.
            return Ok(Some(VcpuExit::Hlt));
        }
        let reply = hw.request_tlb(operation.command, argument, entry);
        if let Some(change) = reply.change {
            hw.publish_tlb(change);
        }
        operation.publish(reply.value, |dst, value| {
            self.regs.r[usize::from(dst)] = value;
        });
        self.retire_service()
    }

    pub(super) fn command_threads(&mut self, command: ThreadCommand, mask: Option<u8>) -> Outcome {
        let mask = mask.map(|source| self.general(source));
        if self.privileged().is_none() {
            return DENIED;
        }
        let outcome = self.retire_service()?;
        debug_assert!(outcome.is_none(), "a command without an access");
        if self
            .privileged()
            .is_some_and(|hw| hw.select_threads(command, mask))
        {
            self.retire_thread(command);
            if self.hardware().is_some_and(Hardware::idle) {
                return Ok(Some(VcpuExit::Hlt));
            }
        }
        Ok(None)
    }
}
