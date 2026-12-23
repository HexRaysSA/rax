//! Host-independent execution of the actual Intel capability/initialization path.
#[allow(unused_imports)]
#[path = "../../../crates/backend/src/hvf/x86_64/native/bindings.rs"]
mod bindings;
#[path = "../../../crates/backend/src/hvf/x86_64/native/registers/controls.rs"]
mod controls;
#[allow(dead_code)]
#[path = "../../../crates/backend/src/hvf/x86_64/native/execution/run_loop.rs"]
mod run_loop;
use bindings::*;
use controls::{ControlAccess, ControlError, REQUESTS, initialize, value};
use rax_backend::hvf::{common::status, x86_64::registers};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    Read(u32),
    Write(hv_vmx_vmcs_field_t, u64),
}
struct Host {
    caps: [u64; 4],
    trace: Vec<Call>,
    committed: Vec<(hv_vmx_vmcs_field_t, u64)>,
    fail_at: Option<usize>,
    reject_link_pointer: bool,
    exception_bitmap: u64,
}
impl Host {
    fn new() -> Self {
        Self {
            caps: [u64::from(u32::MAX) << 32; 4],
            trace: vec![],
            committed: vec![],
            fail_at: None,
            reject_link_pointer: false,
            exception_bitmap: 0,
        }
    }
    fn call(&mut self, call: Call) -> Result<(), usize> {
        let at = self.trace.len();
        self.trace.push(call);
        if self.fail_at == Some(at) {
            Err(at)
        } else {
            Ok(())
        }
    }
}
impl ControlAccess for Host {
    type Error = usize;
    fn capability(&mut self, field: hv_vmx_capability_t) -> Result<u64, usize> {
        self.call(Call::Read(field))?;
        let index = REQUESTS
            .iter()
            .position(|x| x.0 == field)
            .expect("unneeded capability query");
        Ok(self.caps[index])
    }
    fn write(&mut self, field: hv_vmx_vmcs_field_t, data: u64) -> Result<(), usize> {
        self.call(Call::Write(field, data))?;
        if self.reject_link_pointer && field == hv_vmx_vmcs_field_t::VMCS_GUEST_LINK_POINTER {
            return Err(self.trace.len() - 1);
        }
        self.committed.push((field, data));
        if field == hv_vmx_vmcs_field_t::VMCS_CTRL_EXC_BITMAP {
            self.exception_bitmap = data;
        }
        Ok(())
    }
}

#[test]
fn constructor_preserves_sdk_owned_exception_intercepts() {
    for bitmap in [0, 1 << 18, (1 << 1) | (1 << 3), u64::from(u32::MAX)] {
        let mut host = Host::new();
        host.exception_bitmap = bitmap;
        initialize(&mut host).unwrap();
        assert_eq!(host.exception_bitmap, bitmap, "lost SDK bitmap {bitmap:#x}");
        assert!(
            !host
                .committed
                .iter()
                .any(|(field, _)| { *field == hv_vmx_vmcs_field_t::VMCS_CTRL_EXC_BITMAP })
        );
    }
}
#[test]
fn every_individual_capability_bit_obeys_required_and_allowed_masks() {
    for bit in 0..32 {
        let mask = 1u32 << bit;
        for required in [false, true] {
            for allowed in [false, true] {
                for requested in [false, true] {
                    let cap = (u64::from(u32::MAX & if allowed { u32::MAX } else { !mask }) << 32)
                        | if required { u64::from(mask) } else { 0 };
                    let got = value::<usize>(19, cap, if requested { u64::from(mask) } else { 0 });
                    let expected = if required && !allowed {
                        Err(ControlError::Inconsistent {
                            capability: 19,
                            bits: u64::from(mask),
                        })
                    } else if requested && !allowed {
                        Err(ControlError::Unsupported {
                            capability: 19,
                            bits: u64::from(mask),
                        })
                    } else {
                        Ok(if required || requested {
                            u64::from(mask)
                        } else {
                            0
                        })
                    };
                    assert_eq!(
                        got, expected,
                        "bit{bit} required{required} allowed{allowed} requested{requested}"
                    );
                }
            }
        }
    }
    assert_eq!(
        value::<usize>(3, u64::MAX, 1 << 40),
        Err(ControlError::Unsupported {
            capability: 3,
            bits: 1 << 40
        })
    );
}
#[test]
fn seeded_full_width_masks_preserve_all_mandatory_and_forbidden_bits() {
    let mut seed = 0xe427_b65d_u32;
    for _ in 0..65536 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let allowed = seed;
        let required = seed.rotate_left(7) & allowed;
        let requested = seed.rotate_right(11) & allowed;
        let got = value::<usize>(
            7,
            (u64::from(allowed) << 32) | u64::from(required),
            u64::from(requested),
        )
        .unwrap();
        for bit in 0..32 {
            let set = got & (1 << bit) != 0;
            assert_eq!(set, (required | requested) & (1 << bit) != 0);
            if set {
                assert_ne!(allowed & (1 << bit), 0);
            }
        }
        assert_eq!(got >> 32, 0);
    }
}
#[test]
fn complete_initialization_reads_four_banks_before_eight_exact_writes() {
    let mut h = Host::new();
    h.caps[0] |= 1 << 1;
    initialize(&mut h).unwrap();
    assert_eq!(
        &h.trace[..4],
        &[Call::Read(0), Call::Read(1), Call::Read(2), Call::Read(3)]
    );
    use hv_vmx_vmcs_field_t::*;
    assert_eq!(
        h.committed,
        vec![
            (
                VMCS_CTRL_PIN_BASED,
                (1 << 0) | (1 << 1) | (1 << 3) | (1 << 5)
            ),
            (
                VMCS_CTRL_CPU_BASED,
                (1 << 3) | (1 << 7) | (1 << 19) | (1 << 20) | (1 << 24) | (1 << 31)
            ),
            (VMCS_CTRL_CPU_BASED2, (1 << 1) | (1 << 3) | (1 << 7)),
            (VMCS_CTRL_VMENTRY_CONTROLS, (1 << 9) | (1 << 15)),
            (VMCS_CTRL_CR0_MASK, 1 << 5),
            (VMCS_CTRL_CR0_SHADOW, 1 << 5),
            (VMCS_CTRL_CR4_MASK, 0),
            (VMCS_CTRL_CR4_SHADOW, 0),
        ]
    );
    assert_eq!(h.trace.len(), 12);
}
#[test]
fn every_capability_api_error_stops_before_any_vmcs_mutation() {
    for fail in 0..4 {
        let mut h = Host::new();
        h.fail_at = Some(fail);
        assert_eq!(initialize(&mut h), Err(ControlError::Host(fail)));
        assert_eq!(h.trace.len(), fail + 1);
        assert!(h.committed.is_empty());
    }
}
#[test]
fn every_missing_requested_control_is_reported_before_any_write() {
    for (bank, (field, _, requested)) in REQUESTS.into_iter().enumerate() {
        for bit in 0..32 {
            let mask = 1u64 << bit;
            if requested & mask == 0 {
                continue;
            }
            let mut h = Host::new();
            h.caps[bank] &= !(mask << 32);
            assert_eq!(
                initialize(&mut h),
                Err(ControlError::Unsupported {
                    capability: field,
                    bits: mask
                })
            );
            assert_eq!(h.trace.len(), 4);
            assert!(h.committed.is_empty());
        }
    }
}
#[test]
fn contradictory_masks_fail_for_every_bank_and_bit_before_writes() {
    for (bank, (field, _, _)) in REQUESTS.into_iter().enumerate() {
        for bit in 0..32 {
            let mask = 1u64 << bit;
            let mut h = Host::new();
            h.caps[bank] = (h.caps[bank] & !(mask << 32)) | mask;
            assert_eq!(
                initialize(&mut h),
                Err(ControlError::Inconsistent {
                    capability: field,
                    bits: mask
                })
            );
            assert_eq!(h.trace.len(), 4);
            assert!(h.committed.is_empty());
        }
    }
}
#[test]
fn every_write_failure_preserves_prior_commits_and_stops_the_sequence() {
    let mut baseline = Host::new();
    initialize(&mut baseline).unwrap();
    for fail in 4..12 {
        let mut h = Host::new();
        h.fail_at = Some(fail);
        assert_eq!(initialize(&mut h), Err(ControlError::Host(fail)));
        assert_eq!(h.trace, baseline.trace[..=fail]);
        assert_eq!(h.committed, baseline.committed[..fail - 4]);
    }
}

#[path = "../../../crates/backend/src/hvf/x86_64/native/registers/fp/fingerprint.rs"]
mod intel_cpuid_profile;

#[test]
fn native_profile_ignores_enabled_xsave_lengths_but_retains_capabilities() {
    for (subleaf, first, second) in [
        (0, [0xe7, 832, 2688, 0], [0xe7, 2688, 2688, 0]),
        (1, [15, 832, 0x100, 0], [15, 2432, 0x100, 0]),
    ] {
        let normalized = intel_cpuid_profile::normalize(0x0d, subleaf, first);
        assert_eq!(
            normalized,
            intel_cpuid_profile::normalize(0x0d, subleaf, second)
        );
        assert_eq!(
            (normalized[0], normalized[2], normalized[3]),
            (first[0], first[2], first[3])
        );
    }
    assert_ne!(
        intel_cpuid_profile::normalize(0x0d, 0, [7, 832, 832, 0]),
        intel_cpuid_profile::normalize(0x0d, 0, [0xe7, 832, 2688, 0])
    );
}

#[test]
fn native_profile_preserves_xsave_component_offsets_and_other_feature_bits() {
    for (leaf, subleaf, words) in [
        (0x0d, 2, [256, 576, 0, 0]),
        (7, 0, [0, 0xdead_beef, 0x1234, 0]),
    ] {
        assert_eq!(intel_cpuid_profile::normalize(leaf, subleaf, words), words);
    }
    assert_eq!(
        intel_cpuid_profile::normalize(1, 0, [1, 0x1234_5678, 3, 4]),
        [1, 0x0034_5678, 3, 4]
    );
}

#[test]
fn sdk_private_link_pointer_is_not_written() {
    let mut host = Host::new();
    host.reject_link_pointer = true;
    initialize(&mut host).unwrap();
    assert!(
        host.committed
            .iter()
            .all(|(field, _)| *field != hv_vmx_vmcs_field_t::VMCS_GUEST_LINK_POINTER)
    );
}

#[test]
fn intel_vmx_enables_virtual_nmi_blocking_when_the_capability_exists() {
    for (permitted, required) in [(false, false), (true, false), (true, true)] {
        let mut host = Host::new();
        if !permitted {
            host.caps[0] &= !(PIN_BASED_VIRTUAL_NMIS << 32);
        }
        if required {
            host.caps[0] |= PIN_BASED_VIRTUAL_NMIS;
        }
        initialize(&mut host).unwrap();
        let (field, value) = host.committed[0];
        assert_eq!(field, hv_vmx_vmcs_field_t::VMCS_CTRL_PIN_BASED);
        assert_eq!(value & PIN_BASED_NMI_EXIT, PIN_BASED_NMI_EXIT);
        assert_eq!(
            value & PIN_BASED_VIRTUAL_NMIS,
            PIN_BASED_VIRTUAL_NMIS * u64::from(permitted),
            "permitted={permitted}, required={required}"
        );
    }
}
