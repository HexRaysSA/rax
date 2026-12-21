//! Architectural control-register projection versus paused VMX backing.
use super::*;

fn controls(saved: &mut Context, fields: &[(V, u64)]) {
    for &(field, value) in fields {
        saved
            .vmcs
            .iter_mut()
            .find(|entry| entry.id == field as u32)
            .unwrap()
            .value = value;
        if matches!(field, V::VMCS_CTRL_CR0_MASK | V::VMCS_CTRL_CR4_MASK) {
            saved
                .profile
                .controls
                .iter_mut()
                .find(|entry| entry.id == field as u32)
                .unwrap()
                .value = value;
        }
    }
}

#[test]
fn public_system_projection_uses_control_shadows_only_for_masked_bits() {
    let mut saved = context();
    for (field, value) in [
        (V::VMCS_GUEST_CR0, 0x8001_0031),
        (V::VMCS_CTRL_CR0_MASK, 0x6000_0020),
        (V::VMCS_CTRL_CR0_SHADOW, 0x4000_0010),
        (V::VMCS_GUEST_CR3, 0x23_4000),
        (V::VMCS_GUEST_CR4, 0x660),
        (V::VMCS_CTRL_CR4_MASK, 0x48),
        (V::VMCS_CTRL_CR4_SHADOW, 0x108),
    ] {
        saved
            .vmcs
            .iter_mut()
            .find(|entry| entry.id == field as u32)
            .unwrap()
            .value = value;
    }
    let actual = projection::systems(&saved).unwrap();
    assert_eq!(
        (actual.cr0, actual.cr3, actual.cr4),
        (0xc001_0011, 0x23_4000, 0x628)
    );
}

#[test]
fn checkpoint_accepts_the_complete_legacy_projection_and_rejects_mixed_controls() {
    let mut saved = context();
    controls(
        &mut saved,
        &[
            (V::VMCS_GUEST_CR0, 0x8001_0033),
            (V::VMCS_CTRL_CR0_MASK, 0x6000_0020),
            (V::VMCS_CTRL_CR0_SHADOW, 0x8001_0013),
            (V::VMCS_GUEST_CR4, 0x2260),
            (V::VMCS_CTRL_CR4_MASK, 0x40),
            (V::VMCS_CTRL_CR4_SHADOW, 0x220),
        ],
    );
    refresh(&mut saved);
    let current = saved.encode().unwrap();
    assert_eq!(
        (saved.public.sregs.cr0, saved.public.sregs.cr4),
        (0x8001_0013, 0x2220)
    );
    assert_eq!(
        Context::decode(&current).unwrap().encode().unwrap(),
        current
    );

    // The prior producer copied both backing values to the same wire fields.
    saved.public.sregs.cr0 = 0x8001_0033;
    saved.public.sregs.cr4 = 0x2260;
    let mut legacy = CPU_TAG.to_vec();
    legacy.extend(rax_core::codec::serialize_limited(&saved, CPU_LIMIT).unwrap());
    let decoded = Context::decode(&legacy).unwrap();
    assert_eq!(decoded.encode().unwrap(), legacy);
    decoded
        .admit(
            saved.id,
            &saved.profile,
            &CpuState::X86_64(saved.public.clone()),
            &saved.emulator,
        )
        .unwrap();
    let (later, _) = decoded.projection().unwrap();
    assert_eq!((later.sregs.cr0, later.sregs.cr4), (0x8001_0013, 0x2220));
    assert_eq!(decoded.vmcs(V::VMCS_GUEST_CR0 as u32).unwrap(), 0x8001_0033);
    assert_eq!(decoded.vmcs(V::VMCS_GUEST_CR4 as u32).unwrap(), 0x2260);

    saved.public.sregs.cr4 = 0x2220; // Neither complete projection.
    assert!(saved.encode().is_err());
    let mut mixed = CPU_TAG.to_vec();
    mixed.extend(rax_core::codec::serialize_limited(&saved, CPU_LIMIT).unwrap());
    assert!(Context::decode(&mixed).is_err());
}

#[test]
fn pending_vector_execution_uses_backing_osxsave_when_shadow_differs() {
    const OSXSAVE: u64 = 1 << 18;
    let mut saved = context();
    saved.mmio_debug_complete = true;
    saved.request = Some(Packet::YmmRead {
        address: 0xfee0_0000,
    });
    saved
        .mmio_input
        .begin_ymm(mmio::YmmTransfer {
            index: 15,
            length: 5,
        })
        .unwrap();
    saved
        .registers
        .iter_mut()
        .find(|entry| entry.id == R::HV_X86_XCR0 as u32)
        .unwrap()
        .value = 7;
    for (backing, shadow) in [(OSXSAVE, 0), (0, OSXSAVE)] {
        controls(
            &mut saved,
            &[
                (V::VMCS_CTRL_CR4_MASK, OSXSAVE),
                (V::VMCS_GUEST_CR4, backing),
                (V::VMCS_CTRL_CR4_SHADOW, shadow),
            ],
        );
        refresh(&mut saved);
        assert_eq!(saved.public.sregs.cr4, shadow);
        assert_eq!(saved.validate().is_ok(), backing != 0);
    }
}
