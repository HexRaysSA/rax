//! Exchange of the vCPUs of a parallel run between their threads and the
//! coordinator.

use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, PoisonError};

use crate::vcpu::VCpu;

/// The place of one vCPU while no thread executes it.
pub(super) struct HandoffSlot(Mutex<Option<Box<dyn VCpu>>>);

impl HandoffSlot {
    pub(super) fn new(vcpu: Box<dyn VCpu>) -> Self {
        Self(Mutex::new(Some(vcpu)))
    }

    /// Take the vCPU for execution, or `None` while another thread has it. The
    /// returned value puts the vCPU back when it is dropped, so a thread that
    /// ends with an error leaves the vCPU to the VM.
    pub(super) fn check_out(&self) -> Option<CheckedOutVcpu<'_>> {
        let vcpu = self.take()?;
        Some(CheckedOutVcpu {
            slot: self,
            vcpu: Some(vcpu),
        })
    }

    pub(super) fn take(&self) -> Option<Box<dyn VCpu>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).take()
    }

    pub(super) fn put(&self, vcpu: Box<dyn VCpu>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(vcpu);
    }
}

/// A vCPU that belongs to one thread until this value is dropped.
pub(super) struct CheckedOutVcpu<'a> {
    slot: &'a HandoffSlot,
    /// Present until the drop.
    vcpu: Option<Box<dyn VCpu>>,
}

impl Deref for CheckedOutVcpu<'_> {
    type Target = dyn VCpu;

    fn deref(&self) -> &Self::Target {
        self.vcpu
            .as_deref()
            .expect("a checked out vCPU stays until it is dropped")
    }
}

impl DerefMut for CheckedOutVcpu<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.vcpu
            .as_deref_mut()
            .expect("a checked out vCPU stays until it is dropped")
    }
}

impl Drop for CheckedOutVcpu<'_> {
    fn drop(&mut self) {
        if let Some(vcpu) = self.vcpu.take() {
            self.slot.put(vcpu);
        }
    }
}
