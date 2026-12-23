use super::*;
use std::sync::Arc;
use vm_memory::{GuestAddress, GuestMemoryMmap};
#[test]
fn actual_legacy_platform_context_and_new_profile_roundtrip() {
    let bytes = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../docs/development/arm-fhm/legacy-s3c-v1.bin"
    ));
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
    // Public projection emitted by the legacy producer.
    state.regs.spsr = 0;
    state.sregs = Default::default();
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
    use rax_isa_arm::aarch32::cpu::ProcessorMode;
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
    use rax_isa_arm::aarch32::cpu::{ProcessorMode, Psr};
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
            &codec::serialize(&(&decoded, hstr)).unwrap(),
        ]
        .concat(),
    };
    assert!(cpu.apply_context_record(&with_spsr(SAVED), &v4).is_err());
    cpu.cpu.spsr_svc = Psr::default();
    let mut v4_public = with_spsr(0).as_aarch32().unwrap().clone();
    v4_public.sregs = Default::default();
    cpu.apply_context_record(&CpuState::Aarch32(v4_public), &v4)
        .unwrap();
    assert_eq!(
        cpu.get_state().unwrap().as_aarch32().unwrap().regs.spsr,
        SAVED
    );
}

#[test]
fn platform_public_cp15_state_is_visible_to_guest_and_roundtrips() {
    use rax_isa_arm::aarch32::system::cp15::Sctlr;
    use vm_memory::Bytes;

    const CODE: u32 = S3C_RAM_BASE + 0x100;
    let mem = Arc::new(
        GuestMemoryMmap::from_ranges(&[(GuestAddress(u64::from(S3C_RAM_BASE)), 0x4000)]).unwrap(),
    );
    let mut cpu = Armv6Vcpu::new(0, mem.clone());
    cpu.cpu.cp15.ttbr0 = 0x1234_5678_0000_0000;
    cpu.cpu.cp15.ttbr1 = 0xabcd_ef00_0000_0000;
    let mut state = cpu.get_state().unwrap().as_aarch32().unwrap().clone();
    state.regs.pc = CODE;
    state.sregs.sctlr = cpu.cpu.cp15.sctlr.bits() | (1 << 13);
    state.sregs.vbar = Sctlr::from_bits(state.sregs.sctlr).vector_base();
    state.sregs.ttbr0 = 0x5000_0000;
    state.sregs.ttbr1 = 0x5010_0000;
    state.sregs.ttbcr = 1;
    state.sregs.dacr = 0x5555_5555;
    state.sregs.dfsr = 5;
    state.sregs.ifsr = 7;
    state.sregs.dfar = 0x2000_0000;
    state.sregs.ifar = 0x3000_0000;
    state.sregs.contextidr = 0xa1b2_c3d4;
    let encoded = codec::serialize(&state.sregs).unwrap();

    cpu.set_state(&CpuState::Aarch32(state)).unwrap();
    let public = cpu.get_state().unwrap();
    assert_eq!(
        codec::serialize(&public.as_aarch32().unwrap().sregs).unwrap(),
        encoded,
        "CP15 public setter discarded guest-visible registers"
    );
    assert_eq!(cpu.cpu.cp15.ttbr0, 0x1234_5678_5000_0000);
    assert_eq!(cpu.cpu.cp15.ttbr1, 0xabcd_ef00_5010_0000);

    // Guest MRC p15,0,r2,c13,c0,1, followed by MCR p15,0,r1,c13,c0,1.
    for (offset, word) in [(0, 0xee1d_2f30u32), (4, 0xee0d_1f30)] {
        mem.write_obj(word.to_le(), GuestAddress(u64::from(CODE + offset)))
            .unwrap();
    }
    cpu.cpu.regs[1] = 0x8765_4321;
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.cpu.regs[2], 0xa1b2_c3d4);
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(
        cpu.get_state()
            .unwrap()
            .as_aarch32()
            .unwrap()
            .sregs
            .contextidr,
        0x8765_4321
    );

    // Turn translation on through the same public setter. The first-level
    // table maps virtual section 16 onto the physical code section.
    mem.write_obj(
        (S3C_RAM_BASE | 0xc02).to_le(),
        GuestAddress(u64::from(S3C_RAM_BASE) + 16 * 4),
    )
    .unwrap();
    let mut translated = cpu.get_state().unwrap().as_aarch32().unwrap().clone();
    translated.regs.pc = 0x0100_0100;
    translated.sregs.sctlr |= 1;
    cpu.set_state(&CpuState::Aarch32(translated)).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(cpu.cpu.regs[15], 0x0100_0104);
    assert_eq!(cpu.cpu.regs[2], 0x8765_4321);
}

#[test]
fn checkpoint_admits_only_the_versioned_cp15_projection() {
    let mem = Arc::new(
        GuestMemoryMmap::from_ranges(&[(GuestAddress(u64::from(S3C_RAM_BASE)), 0x4000)]).unwrap(),
    );
    let mut cpu = Armv6Vcpu::new(0, mem);
    cpu.cpu.cp15.ttbr0 = 0x1234_5678_5000_0000;
    cpu.cpu.cp15.contextidr = 0x8765_4321;
    let public = cpu.get_state().unwrap();
    let current = cpu.capture_context_record().unwrap();
    let mut old_public = public.as_aarch32().unwrap().clone();
    old_public.sregs = Default::default();
    let old_public = CpuState::Aarch32(old_public);
    let mut old_private = current.clone();
    old_private.data[..8].copy_from_slice(b"RAXS3C06");

    assert!(
        cpu.apply_context_record(&old_public, &current).is_err(),
        "current checkpoint admitted a missing CP15 projection"
    );
    assert_eq!(cpu.capture_context_record().unwrap(), current);
    assert!(cpu.apply_context_record(&public, &old_private).is_err());
    cpu.apply_context_record(&public, &current).unwrap();
    cpu.cpu.cp15.ttbr0 = 0;
    cpu.cpu.cp15.contextidr = 0;
    cpu.apply_context_record(&old_public, &old_private).unwrap();
    assert_eq!(cpu.cpu.cp15.ttbr0, 0x1234_5678_5000_0000);
    assert_eq!(cpu.cpu.cp15.contextidr, 0x8765_4321);

    // Public-only records from older producers carried a zero CP15 row.
    cpu.restore_checkpoint_context(&old_public, &Default::default(), None)
        .unwrap();
    assert_eq!(cpu.cpu.cp15.contextidr, 0x8765_4321);
    let mut state = public.as_aarch32().unwrap().clone();
    state.sregs.contextidr = 0x1020_3040;
    cpu.restore_checkpoint_context(&CpuState::Aarch32(state), &Default::default(), None)
        .unwrap();
    assert_eq!(cpu.cpu.cp15.contextidr, 0x1020_3040);
}
