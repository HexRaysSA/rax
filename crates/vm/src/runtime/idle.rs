//! The sleep of a halted vCPU in a parallel run.

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use rax_core::error::Result;
use rax_devices::interrupt::lapic::LocalApic;

use crate::vcpu::{ClockIdle, VCpu};

/// Its thread looks for interrupts itself after this time, because no other
/// thread wakes a vCPU for an interrupt of its own timer.
const LONGEST_SLEEP: Duration = Duration::from_millis(2);

/// How long the thread of the halted `vcpu` may sleep: until the next interrupt
/// of its timer, if that is known. `apic` is its software local APIC.
pub(super) fn sleep_limit(vcpu: &dyn VCpu, apic: Option<&Mutex<LocalApic>>) -> Result<Duration> {
    let quanta = match vcpu.clock_idle()? {
        ClockIdle::Waiting { timer_delay_quanta } => timer_delay_quanta,
        ClockIdle::Runnable => None,
    };
    // Quanta are thirds of a nanosecond.
    let of_cpu = quanta.map(|quanta| u64::try_from(quanta.div_ceil(3)).unwrap_or(u64::MAX));
    let of_apic = apic.and_then(|apic| {
        apic.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .nanos_to_timer_interrupt()
    });
    let next = of_cpu.into_iter().chain(of_apic).min();
    Ok(next.map_or(LONGEST_SLEEP, |nanos| {
        Duration::from_nanos(nanos).min(LONGEST_SLEEP)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vcpu::{CpuState, VcpuExit};

    /// A vCPU that waits for its timer, as an AArch64 or a RISC-V one does.
    struct Waiting(Option<u128>);

    impl VCpu for Waiting {
        fn run(&mut self) -> Result<VcpuExit> {
            Ok(VcpuExit::Hlt)
        }

        fn get_state(&self) -> Result<CpuState> {
            unreachable!("the state of an idle vCPU is not needed")
        }

        fn set_state(&mut self, _state: &CpuState) -> Result<()> {
            unreachable!("the state of an idle vCPU is not needed")
        }

        fn complete_io_in(&mut self, _data: &[u8]) {}

        fn id(&self) -> u32 {
            0
        }

        fn clock_idle(&self) -> Result<ClockIdle> {
            Ok(ClockIdle::Waiting {
                timer_delay_quanta: self.0,
            })
        }
    }

    fn apic(count: u32) -> Mutex<LocalApic> {
        let mut apic = LocalApic::new(0);
        apic.write_register(0x320, 0x41); // One interrupt with vector 41h.
        apic.write_register(0x3e0, 0b1011); // Divide by one.
        apic.write_register(0x380, count);
        Mutex::new(apic)
    }

    #[test]
    fn a_halted_cpu_wakes_for_its_own_timer() {
        for (quanta, nanos) in [(0, 0), (1, 1), (3, 1), (300_000, 100_000)] {
            let limit = sleep_limit(&Waiting(Some(quanta)), None).unwrap();
            assert_eq!(limit, Duration::from_nanos(nanos));
        }
        let far = Some(u128::MAX);
        assert_eq!(sleep_limit(&Waiting(far), None).unwrap(), LONGEST_SLEEP);
        assert_eq!(sleep_limit(&Waiting(None), None).unwrap(), LONGEST_SLEEP);
    }

    #[test]
    fn a_halted_cpu_wakes_for_the_timer_of_its_apic() {
        let limit = sleep_limit(&Waiting(None), Some(&apic(50_000))).unwrap();
        assert!(limit <= Duration::from_micros(50), "{limit:?}");
        let limit = sleep_limit(&Waiting(Some(30)), Some(&apic(u32::MAX))).unwrap();
        assert_eq!(limit, Duration::from_nanos(10));
        let stopped = Mutex::new(LocalApic::new(0));
        let limit = sleep_limit(&Waiting(None), Some(&stopped)).unwrap();
        assert_eq!(limit, LONGEST_SLEEP);
    }
}
