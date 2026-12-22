//! Console UART interrupt lines on the PIC and native IRQ chips.
use super::*;

pub(in crate::runtime) fn publish_native_serial_irq(
    vm: &dyn Vm,
    irq: u32,
    pending: bool,
) -> Result<()> {
    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
    if let Some(kvm) = vm.as_any().downcast_ref::<KvmVm>() {
        return kvm.set_irq_line_if_changed(irq, pending);
    }
    vm.set_irq_line(irq, pending)
}

pub(in crate::runtime) fn drive_legacy_serial_irq(
    vm: &dyn Vm,
    pic: &Arc<std::sync::Mutex<DualPic>>,
    serial_irq: Option<u32>,
    pending: bool,
) {
    let Some(irq) = serial_irq else {
        return;
    };

    if let Ok(mut pic) = pic.lock() {
        pic.set_irq(irq as u8, pending);
    }

    if vm.uses_native_x86_irqchip() {
        if let Err(e) = publish_native_serial_irq(vm, irq, pending) {
            debug!(irq, pending, error = %e, "failed to drive serial irq line");
        }
    }
}

#[cfg(all(test, feature = "all-guests"))]
mod tests {
    use std::any::Any;

    use vm_memory::GuestMemoryMmap;

    use super::*;
    use crate::vcpu::VCpu;

    #[derive(Default)]
    struct RecordingVm {
        irq_calls: std::sync::Mutex<Vec<(u32, bool)>>,
        native_irqchip: bool,
    }

    impl Vm for RecordingVm {
        fn create_vcpu(&self, _id: u32, _mem: Arc<GuestMemoryMmap>) -> Result<Box<dyn VCpu>> {
            Err(Error::InvalidConfig("unused test vcpu".to_string()))
        }

        fn set_irq_line(&self, irq: u32, level: bool) -> Result<()> {
            self.irq_calls.lock().unwrap().push((irq, level));
            Ok(())
        }

        fn uses_native_x86_irqchip(&self) -> bool {
            self.native_irqchip
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn legacy_serial_irq_drives_pic_and_native_irq_line() {
        let vm = RecordingVm {
            native_irqchip: true,
            ..Default::default()
        };
        let pic = Arc::new(std::sync::Mutex::new(DualPic::new()));

        drive_legacy_serial_irq(&vm, &pic, Some(4), true);

        assert_eq!(vm.irq_calls.lock().unwrap().as_slice(), &[(4, true)]);
        let (master_irr, _, _, _, _, _) = pic.lock().unwrap().debug_info();
        assert_eq!(master_irr & (1 << 4), 1 << 4);
    }

    #[test]
    fn legacy_serial_irq_uses_pic_with_userspace_interrupt_ownership() {
        let vm = RecordingVm::default();
        let pic = Arc::new(std::sync::Mutex::new(DualPic::new()));

        drive_legacy_serial_irq(&vm, &pic, Some(4), true);

        assert!(vm.irq_calls.lock().unwrap().is_empty());
        let (master_irr, _, _, _, _, _) = pic.lock().unwrap().debug_info();
        assert_eq!(master_irr & (1 << 4), 1 << 4);
    }
}
