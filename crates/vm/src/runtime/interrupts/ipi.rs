//! Routing and ordered delivery of x86 interprocessor interrupts.
use super::*;
use crate::snapshot::PendingIpiDelivery;
use std::collections::VecDeque;

impl Vmm {
    pub(in crate::runtime) fn route_interprocessor_requests(&mut self) -> Result<()> {
        if self.checkpoint_config.arch == ArchKind::Aarch64 {
            return self.apply_cpu_power_requests();
        }
        if self.checkpoint_config.arch != ArchKind::X86_64 {
            return Ok(());
        }
        self.route_pc_interrupts()?;
        for (index, cpu) in self.vcpus.iter_mut().enumerate() {
            if let Some(eligible) = cpu.native_run_eligibility()? {
                self.coordinator.online[index] = eligible;
            }
        }
        if !self.resume_ipi_delivery()? {
            return Ok(());
        }
        for source in 0..self.local_apics.len() {
            loop {
                let request = self.local_apics[source]
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                    .take_pending_ipi();
                let Some(request) = request else {
                    break;
                };
                self.coordinator.pending_ipi = Some(PendingIpiDelivery {
                    source: source as u8,
                    request,
                    remaining: None,
                });
                if !self.resume_ipi_delivery()? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn ipi_targets(&self, source: usize, target: &IpiTarget) -> Result<Vec<usize>> {
        let mut targets = Vec::new();
        for (index, controller) in self.local_apics.iter().enumerate() {
            let controller = controller
                .lock()
                .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
            let selected = match target {
                IpiTarget::ToSelf => index == source,
                IpiTarget::AllIncludingSelf => true,
                IpiTarget::AllExcludingSelf => index != source,
                IpiTarget::Physical(id) => *id == 0xff || controller.apic_id() == *id,
                IpiTarget::Logical { destination } => {
                    let logical_id = (controller.read_register(0xd0) >> 24) as u8;
                    let format = controller.read_register(0xe0) >> 28;
                    if *destination == 0xff {
                        true
                    } else if format == 0xf {
                        logical_id & destination != 0
                    } else if format == 0 {
                        logical_id & 0xf0 == destination & 0xf0
                            && logical_id & destination & 0x0f != 0
                    } else {
                        false
                    }
                }
            };
            if selected {
                targets.push(index);
            }
        }
        Ok(targets)
    }

    fn resolve_ipi_targets(&self, source: usize, request: &IpiRequest) -> Result<VecDeque<u8>> {
        let mut targets = self.ipi_targets(source, request.target())?;
        if matches!(request, IpiRequest::LowestPriority { .. }) {
            let mut lowest = None;
            for index in targets {
                if !self.coordinator.online[index] {
                    continue;
                }
                let lapic = self.local_apics[index]
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
                if !lapic.is_enabled() {
                    continue;
                }
                let priority = lapic.read_register(0xa0) & 0xff;
                let key = (priority, lapic.apic_id(), index);
                if lowest.is_none_or(|previous| key < previous) {
                    lowest = Some(key);
                }
            }
            targets = lowest.into_iter().map(|(_, _, index)| index).collect();
        }
        Ok(targets.into_iter().map(|index| index as u8).collect())
    }

    /// Return whether there is room to admit the next IPI in delivery order.
    fn resume_ipi_delivery(&mut self) -> Result<bool> {
        let Some(mut delivery) = self.coordinator.pending_ipi.take() else {
            return Ok(true);
        };
        let result = self.apply_ipi_delivery(&mut delivery);
        let complete = delivery
            .remaining
            .as_ref()
            .is_some_and(|targets| targets.is_empty());
        if !complete {
            self.coordinator.pending_ipi = Some(delivery);
        }
        result.map(|()| complete)
    }

    fn apply_ipi_delivery(&mut self, delivery: &mut PendingIpiDelivery) -> Result<()> {
        if delivery.remaining.is_none() {
            delivery.remaining =
                Some(self.resolve_ipi_targets(usize::from(delivery.source), &delivery.request)?);
        }
        let remaining = delivery.remaining.as_mut().unwrap();
        while let Some(index) = remaining.front().copied().map(usize::from) {
            match &delivery.request {
                IpiRequest::Fixed { vector, .. } | IpiRequest::LowestPriority { vector, .. } => {
                    self.local_apics[index]
                        .lock()
                        .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                        .receive_fixed_interrupt(*vector);
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(crate::sync::kick_bits::IRQ);
                    }
                }
                IpiRequest::Nmi { .. } => {
                    self.local_apics[index]
                        .lock()
                        .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                        .set_pending_nmi();
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(crate::sync::kick_bits::IPI);
                    }
                }
                IpiRequest::Init { .. } => {
                    // Intel HVF reports these retained exits without changing
                    // owner state. INIT would discard the exit. A debugger can
                    // keep its owner stopped while allowing a peer to run.
                    if self.backend_kind == BackendKind::Hvf
                        && self.vcpus[index].resume_native_device_io()?.is_some()
                    {
                        return Ok(());
                    }
                    self.initialize_x86_cpu(index)?;
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(crate::sync::kick_bits::IPI);
                    }
                }
                IpiRequest::Sipi { vector, .. } => {
                    self.start_x86_cpu(index, *vector)?;
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(crate::sync::kick_bits::IPI | crate::sync::kick_bits::WAKE);
                    }
                }
                IpiRequest::Smi { .. } => {
                    // Unsupported delivery is terminal, as it was before retries.
                    remaining.clear();
                    return Err(Error::Emulator(
                        "interprocessor SMI requires an implemented SMM entry contract".into(),
                    ));
                }
            }
            remaining.pop_front();
        }
        Ok(())
    }
}
