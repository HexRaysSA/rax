//! KVM extended state setup for the differential fixtures.

use super::{KvmOracle, XCR0_AVX512};
use kvm_ioctls::VcpuFd;

pub(super) fn set(vcpu: &VcpuFd, value: u64) -> Result<(), String> {
    let mut xcrs = kvm_bindings::kvm_xcrs::default();
    xcrs.nr_xcrs = 1;
    xcrs.xcrs[0].xcr = 0;
    xcrs.xcrs[0].value = value;
    vcpu.set_xcrs(&xcrs).map_err(|e| format!("set_xcrs: {e:?}"))
}

// CPUID.0DH:0.EAX advertises the low XCR0 bits KVM exposes to the guest.
// Keep the x87, SSE, YMM and AVX-512 dependencies intact. Scalar compatibility
// cases (including INTO) can run even if KVM rejects AVX-512 state.
fn compat_xcr0(supported: u32) -> Option<u64> {
    [XCR0_AVX512, 0x7, 0x3, 0x1]
        .into_iter()
        .find(|&mask| u64::from(supported) & mask == mask)
}

impl KvmOracle {
    pub(super) fn enable_compat_xcr0(&self, vcpu: &VcpuFd) -> Result<(), String> {
        let value = self
            .supported_cpuid
            .as_slice()
            .iter()
            .find(|entry| entry.function == 0xD && entry.index == 0)
            .and_then(|entry| compat_xcr0(entry.eax))
            .ok_or("KVM does not advertise an x87-capable XCR0")?;
        set(vcpu, value)
    }
}

#[test]
fn compat_enables_only_complete_supported_state_groups() {
    assert_eq!(compat_xcr0(0), None);
    assert_eq!(compat_xcr0(0xE6), None);
    assert_eq!(compat_xcr0(0x1), Some(0x1));
    assert_eq!(compat_xcr0(0x3), Some(0x3));
    assert_eq!(compat_xcr0(0x7), Some(0x7));
    assert_eq!(compat_xcr0(0x67), Some(0x7));
    assert_eq!(compat_xcr0(0xE7), Some(XCR0_AVX512));
    assert_eq!(compat_xcr0(u32::MAX), Some(XCR0_AVX512));
}
