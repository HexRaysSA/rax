use super::*;
use std::sync::Arc;
use vm_memory::{GuestAddress, GuestMemoryMmap};
#[test]
fn actual_legacy_platform_context_and_new_profile_roundtrip() {
    let bytes = include_bytes!("../../../docs/development/arm-fhm/legacy-s3c-v1.bin");
    let mem =
        Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0x50000000), 0x4000)]).unwrap());
    let mut cpu = Armv6Vcpu::new(0, mem);
    let old = Context::decode(bytes, 0).unwrap();
    assert_eq!(old.cpu.regs[0], 0x123);
    assert_eq!(old.cpu.regs[15], 0x50000000);
    assert_eq!(old.instruction_count, 0);
    assert_eq!(old.cpu.cp15.id_isar6, 1 << 8);
    let CpuState::Aarch32(mut state) = public_state(&old.cpu) else {
        unreachable!();
    };
    state.regs.spsr = 0; // Public projection emitted by the legacy producer.
    let state = CpuState::Aarch32(state);
    cpu.apply_context_record(
        &state,
        &BackendContext {
            kind: S3C64XX_CONTEXT,
            data: bytes.to_vec(),
        },
    )
    .unwrap();
    cpu.cpu.cp15.id_isar6 = 0;
    let raw = cpu.capture_context_record().unwrap();
    assert!(raw.data.starts_with(PUBLIC_TAG));
    let state = cpu.get_state().unwrap();
    cpu.cpu.cp15.id_isar6 = 1 << 8;
    cpu.apply_context_record(&state, &raw).unwrap();
    assert_eq!(cpu.cpu.cp15.id_isar6, 0);
    let before = cpu.capture_context_record().unwrap();
    let mut malformed = raw.clone();
    malformed.data.push(0);
    assert!(cpu.apply_context_record(&state, &malformed).is_err());
    assert_eq!(cpu.capture_context_record().unwrap(), before);
}

#[test]
fn public_state_roundtrips_banked_spsr() {
    use crate::isa::arm::ProcessorMode;
    const SVC: u32 = ProcessorMode::Supervisor as u32;
    const IRQ: u32 = ProcessorMode::Irq as u32;
    const USER: u32 = ProcessorMode::User as u32;
    const SAVED_SVC: u32 = 0x6000_0030;
    const SAVED_IRQ: u32 = 0xa000_001f;

    let mem =
        Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0x50000000), 0x4000)]).unwrap());
    let mut cpu = Armv6Vcpu::new(0, mem);
    let mut state = cpu.get_state().unwrap().as_aarch32().unwrap().clone();

    state.regs.cpsr = SVC;
    state.regs.spsr = SAVED_SVC;
    cpu.set_state(&CpuState::Aarch32(state.clone())).unwrap();
    assert_eq!(
        cpu.get_state().unwrap().as_aarch32().unwrap().regs.spsr,
        SAVED_SVC
    );

    state.regs.cpsr = IRQ;
    state.regs.spsr = SAVED_IRQ;
    cpu.set_state(&CpuState::Aarch32(state.clone())).unwrap();
    assert_eq!(
        cpu.get_state().unwrap().as_aarch32().unwrap().regs.spsr,
        SAVED_IRQ
    );
    assert_eq!(cpu.cpu.spsr_irq.to_u32(), SAVED_IRQ);
    assert_eq!(cpu.cpu.spsr_svc.to_u32(), SAVED_SVC);

    state.regs.cpsr = USER;
    state.regs.spsr = u32::MAX;
    cpu.set_state(&CpuState::Aarch32(state)).unwrap();
    assert_eq!(cpu.get_state().unwrap().as_aarch32().unwrap().regs.spsr, 0);
    assert_eq!(cpu.cpu.spsr_irq.to_u32(), SAVED_IRQ);
    assert_eq!(cpu.cpu.spsr_svc.to_u32(), SAVED_SVC);
}

#[test]
fn checkpoint_admits_only_the_versioned_spsr_projection() {
    use crate::isa::arm::{ProcessorMode, Psr};
    const SAVED: u32 = 0x6000_0030;
    let mem = Arc::new(
        GuestMemoryMmap::from_ranges(&[(GuestAddress(u64::from(S3C_RAM_BASE)), 0x4000)]).unwrap(),
    );
    let mut cpu = Armv6Vcpu::new(0, mem);
    cpu.cpu.change_mode(ProcessorMode::Supervisor);
    cpu.cpu.spsr_svc = Psr::from_u32(SAVED);
    let state = cpu.get_state().unwrap();
    let current = cpu.capture_context_record().unwrap();

    let with_spsr = |spsr| {
        let mut changed = state.as_aarch32().unwrap().clone();
        changed.regs.spsr = spsr;
        CpuState::Aarch32(changed)
    };
    assert!(cpu.apply_context_record(&with_spsr(0), &current).is_err());
    assert!(
        cpu.apply_context_record(&with_spsr(0x9000_0010), &current)
            .is_err()
    );
    assert_eq!(cpu.capture_context_record().unwrap(), current);
    cpu.apply_context_record(&with_spsr(SAVED), &current)
        .unwrap();

    let decoded = Context::decode(&current.data, 0).unwrap();
    let hstr = decoded.cpu.standalone_hstr.unwrap_or_default();
    let v4 = BackendContext {
        kind: S3C64XX_CONTEXT,
        data: [
            CHECKPOINT_TAG.as_slice(),
            &crate::codec::serialize(&(&decoded, hstr)).unwrap(),
        ]
        .concat(),
    };
    assert!(cpu.apply_context_record(&with_spsr(SAVED), &v4).is_err());
    cpu.cpu.spsr_svc = Psr::default();
    cpu.apply_context_record(&with_spsr(0), &v4).unwrap();
    assert_eq!(
        cpu.get_state().unwrap().as_aarch32().unwrap().regs.spsr,
        SAVED
    );
}
