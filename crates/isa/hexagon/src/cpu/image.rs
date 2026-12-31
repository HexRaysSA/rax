//! Copies of the state between two packets, with which `RAX_JIT_VERIFY` takes
//! the work of a function back and compares it with the packet transaction.
use super::*;
use crate::hardware::Hardware;
use crate::hvm::Hvm;
use crate::{HexagonClockControls, HexagonDma, HexagonTraceEvent, HexagonTracePorts};
use std::sync::mpsc;

/// All that a packet can change, apart from memory. The caches of the CPU are
/// not part of it, because they do not change what a packet does.
pub(crate) struct StateImage {
    pub(crate) regs: Box<HexagonRegisters>,
    hvm: Option<Hvm>,
    hardware: Option<Box<Hardware>>,
    dma: HexagonDma,
    clocks: HexagonClockControls,
    fp_trap_enables: Option<u8>,
    halted: bool,
    packets: u64,
    reservation: Option<Reservation>,
}

impl StateImage {
    /// Names of the parts that differ, without the registers of the program.
    pub(crate) fn different_parts(&self, other: &Self) -> Vec<String> {
        let mut parts = Vec::new();
        if self.hvm != other.hvm {
            parts.push(format!("{:?} is not {:?}", self.hvm, other.hvm));
        }
        if self.hardware != other.hardware {
            let read = |image: &Self, index| image.hardware.as_ref().map(|hw| hw.read(index));
            let differs = |index: &u8| read(self, *index) != read(other, *index);
            let registers: Vec<_> = (0..128).filter(differs).collect();
            parts.push(format!("Monitor state, supervisor registers {registers:?}"));
        }
        if self.dma != other.dma {
            parts.push(format!("{:?} is not {:?}", self.dma, other.dma));
        }
        if self.clocks != other.clocks {
            parts.push("clocks".into());
        }
        let small = |image: &Self| {
            let numbers = (image.fp_trap_enables, image.halted, image.packets);
            (numbers, image.reservation)
        };
        if small(self) != small(other) {
            parts.push(format!(
                "FP traps, halt, packets and reservation: {:?} is not {:?}",
                small(self),
                small(other)
            ));
        }
        parts
    }
}

impl HexagonVcpu {
    pub(crate) fn state_image(&self) -> StateImage {
        debug_assert!(self.effects.initial.is_none(), "inside of a packet");
        StateImage {
            regs: Box::new(self.regs.clone()),
            hvm: self.hvm.clone(),
            hardware: self.hardware.clone(),
            dma: self.dma,
            clocks: self.clocks,
            fp_trap_enables: self.fp_trap_enables,
            halted: self.halted,
            packets: self.packets,
            reservation: self.monitor.get(),
        }
    }

    pub(crate) fn restore_image(&mut self, image: StateImage) {
        self.regs = *image.regs;
        self.hvm = image.hvm;
        self.hardware = image.hardware;
        self.dma = image.dma;
        self.clocks = image.clocks;
        self.fp_trap_enables = image.fp_trap_enables;
        self.halted = image.halted;
        self.packets = image.packets;
        match image.reservation {
            Some(reservation) => self.monitor.mark(reservation.address, reservation.size),
            None => self.monitor.clear(),
        }
    }

    /// Whether other processors see the state of this one before its packet
    /// has retired.
    pub(crate) fn shares_state(&self) -> bool {
        self.hvm.as_ref().is_some_and(|vm| vm.cluster.0.is_some())
    }

    /// Call `run` and return the old bytes of all stores that it has made
    /// outside of a transaction, with their addresses.
    pub(crate) fn note_stores<R>(
        &mut self,
        run: impl FnOnce(&mut Self) -> R,
    ) -> (R, Vec<(u64, Vec<u8>)>) {
        self.store_log = Some(Default::default());
        let result = run(self);
        let log = self.store_log.take().unwrap_or_default();
        (result, log.into_inner().expect("Hexagon store log"))
    }

    /// Call `run` and return the events of its trace instructions, which do not
    /// reach their ports.
    pub(crate) fn collect_trace<R>(
        &mut self,
        run: impl FnOnce(&mut Self) -> R,
    ) -> (R, Vec<HexagonTraceEvent>) {
        let (observer, events) = mpsc::channel();
        let observed = HexagonTracePorts::observed_by(observer);
        let ports = std::mem::replace(&mut self.debugger.trace, observed);
        let result = run(self);
        self.debugger.trace = ports;
        (result, events.try_iter().collect())
    }

    /// Give these events to the ports.
    pub(crate) fn forward_trace(&self, events: Vec<HexagonTraceEvent>) {
        for event in events {
            self.debugger.trace.forward(event);
        }
    }
}
