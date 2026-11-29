//! Portable admission tests; these fixtures do not establish SDK execution.
use super::*;
use crate::backend::intel_hvf_io::guest_translation::{Paging, PhysicalMemory};
use crate::backend::intel_hvf_xsave::{Component, Layout};

#[test]
fn active_vm_entry_event_must_match_its_checkpoint_state() {
    const IRQ: u64 = 0x8000_0040;
    const NMI: u64 = 0x8000_0202;
    const DB: u64 = 0x8000_0301;
    const GP: u64 = 0x8000_0b0d;
    const MC: u64 = 0x8000_0312;
    const INT: u64 = 0x8000_0480;
    const MTF: u64 = 0x8000_0700;
    let mut mismatches = Vec::new();
    for (name, info, error, length, activity, blocking, misc, accepts) in [
        ("reserved event bit", IRQ | (1 << 12), 0, 0, 0, 0, 0, false),
        ("reserved event type", 0x8000_0140, 0, 0, 0, 0, 0, false),
        ("wrong NMI vector", NMI + 1, 0, 0, 0, 0, 0, false),
        ("wrong exception vector", 0x8000_0320, 0, 0, 0, 0, 0, false),
        ("wrong MTF vector", MTF + 1, 0, 0, 0, 0, 0, false),
        (
            "IRQ with an error code",
            IRQ | (1 << 11),
            0,
            0,
            0,
            0,
            0,
            false,
        ),
        (
            "exception error code overflow",
            GP,
            0x1_0000,
            0,
            0,
            0,
            0,
            false,
        ),
        ("zero INT length", INT, 0, 0, 0, 0, 0, false),
        ("INT length overflow", INT, 0, 16, 0, 0, 0, false),
        ("IRQ in the STI shadow", IRQ, 0, 0, 0, 1, 0, false),
        ("IRQ in the MOV SS shadow", IRQ, 0, 0, 0, 2, 0, false),
        (
            "blocked virtual NMI",
            NMI,
            0,
            0,
            0,
            BLOCKING_BY_NMI,
            0,
            false,
        ),
        ("exception while halted", GP, 0, 0, 1, 0, 0, false),
        ("IRQ in shutdown", IRQ, 0, 0, 2, 0, 0, false),
        ("NMI waiting for SIPI", NMI, 0, 0, 3, 0, 0, false),
        ("invalid activity state", IRQ, 0, 0, 4, 0, 0, false),
        ("IRQ in HLT", IRQ, 0, 0, 1, 0, 0, true),
        ("debug exception in HLT", DB, 0, 0, 1, 0, 0, true),
        ("machine check in shutdown", MC, 0, 0, 2, 0, 0, true),
        ("NMI in shutdown", NMI, 0, 0, 2, 0, 0, true),
        ("pending MTF in HLT", MTF, 0, 0, 1, 0, 0, true),
        ("valid exception payload", GP, 0xffff, 0, 0, 0, 0, true),
        ("valid INT length", INT, 0, 15, 0, 0, 0, true),
        ("zero INT length permitted", INT, 0, 0, 0, 0, 1 << 30, true),
        (
            "unused payloads",
            IRQ,
            0xffff_ffff,
            0xffff_ffff,
            0,
            0,
            0,
            true,
        ),
        (
            "nonpending slot",
            0x001f_ff40,
            0xffff_ffff,
            0xffff_ffff,
            3,
            0,
            0,
            true,
        ),
    ] {
        let mut saved = context();
        saved.profile.capabilities.misc = misc;
        saved
            .profile
            .controls
            .iter_mut()
            .find(|field| field.id == V::VMCS_CTRL_PIN_BASED as u32)
            .unwrap()
            .value = VIRTUAL_NMIS | NMI_EXITING;
        for (id, value) in [
            (V::VMCS_CTRL_PIN_BASED, VIRTUAL_NMIS | NMI_EXITING),
            (V::VMCS_GUEST_CR0, 1),
            (V::VMCS_GUEST_ACTIVITY_STATE, activity),
            (V::VMCS_GUEST_INTERRUPTIBILITY_STATE, blocking),
            (V::VMCS_CTRL_VMENTRY_IRQ_INFO, info),
            (V::VMCS_CTRL_VMENTRY_EXCEPTION_ERROR, error),
            (V::VMCS_CTRL_VMENTRY_INSTRUCTION_LENGTH, length),
        ] {
            saved
                .vmcs
                .iter_mut()
                .find(|field| field.id == id as u32)
                .unwrap()
                .value = value;
        }
        saved
            .registers
            .iter_mut()
            .find(|field| field.id == R::HV_X86_RFLAGS as u32)
            .unwrap()
            .value = 0x202;
        refresh(&mut saved);
        // Construct the bytes independently of encode() to test read admission
        // for files produced before the event checks were present.
        let mut raw = CPU_TAG.to_vec();
        raw.extend(crate::codec::serialize_limited(&saved, CPU_LIMIT).unwrap());
        let captured = saved.encode();
        let decoded = Context::decode(&raw);
        if captured.is_ok() != accepts || decoded.is_ok() != accepts {
            mismatches.push((name, captured.err(), decoded.err()));
        } else if accepts {
            assert_eq!(decoded.unwrap().encode().unwrap(), raw, "{name}");
        }
    }
    assert!(
        mismatches.is_empty(),
        "checkpoint admission: {mismatches:?}"
    );
}

#[test]
fn checkpoint_exception_error_code_follows_event_kind_and_mode() {
    const VALID: u64 = 1 << 31;
    const ERROR_CODE: u64 = 1 << 11;
    let mut mismatches = Vec::new();
    // Intel SDM Vol. 3A §7.3 and Vol. 3C §29.2.4. INT n uses its
    // instruction length even when n names an exception with an error code.
    for (kind, vectors, protected_error) in [
        (3, &[8, 10, 11, 12, 13, 14, 17, 21][..], true),
        (3, &[0, 1, 4, 5, 6, 7, 16, 18, 19, 20], false),
        (4, &[13, 14], false),
    ] {
        for &vector in vectors {
            for cr0 in [0, 1] {
                for has_error in [false, true] {
                    let mut saved = context();
                    let info = VALID | (kind << 8) | vector | (u64::from(has_error) * ERROR_CODE);
                    for (id, value) in [
                        (V::VMCS_GUEST_CR0, cr0),
                        (V::VMCS_CTRL_VMENTRY_IRQ_INFO, info),
                        (V::VMCS_CTRL_VMENTRY_EXCEPTION_ERROR, 0),
                        (V::VMCS_CTRL_VMENTRY_INSTRUCTION_LENGTH, 2),
                    ] {
                        saved
                            .vmcs
                            .iter_mut()
                            .find(|field| field.id == id as u32)
                            .unwrap()
                            .value = value;
                    }
                    refresh(&mut saved);
                    let mut raw = CPU_TAG.to_vec();
                    raw.extend(crate::codec::serialize_limited(&saved, CPU_LIMIT).unwrap());
                    let public = CpuState::X86_64(saved.public.clone());
                    let accepts = has_error == (cr0 != 0 && protected_error);
                    let encoded = saved.encode();
                    let decoded = Context::decode(&raw);
                    let admitted = saved.admit(saved.id, &saved.profile, &public, &saved.emulator);
                    if [encoded.is_ok(), decoded.is_ok(), admitted.is_ok()] != [accepts; 3] {
                        mismatches.push((info, cr0, accepts));
                    } else if accepts {
                        assert_eq!(encoded.unwrap(), raw);
                    }
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "event admission: {mismatches:x?}");
}

#[test]
fn legacy_nmi_context_admission_preserves_a_queued_event_only_with_virtual_blocking() {
    let pin_id = V::VMCS_CTRL_PIN_BASED as u32;
    let entry_id = V::VMCS_CTRL_VMENTRY_IRQ_INFO as u32;
    let shadow_id = V::VMCS_GUEST_INTERRUPTIBILITY_STATE as u32;
    let queued_nmi = 0x8000_0202;
    let mut old = context();
    old.profile
        .controls
        .iter_mut()
        .find(|reg| reg.id == pin_id)
        .unwrap()
        .value = NMI_EXITING;
    old.vmcs
        .iter_mut()
        .find(|reg| reg.id == pin_id)
        .unwrap()
        .value = NMI_EXITING;
    old.vmcs
        .iter_mut()
        .find(|reg| reg.id == entry_id)
        .unwrap()
        .value = queued_nmi;
    let mut destination = old.profile.clone();
    destination
        .controls
        .iter_mut()
        .find(|reg| reg.id == pin_id)
        .unwrap()
        .value |= VIRTUAL_NMIS;
    let public = CpuState::X86_64(old.public.clone());
    let emulator = old.emulator.clone();

    assert!(old.admit(old.id, &old.profile, &public, &emulator).is_err());
    let mut blocked = old.clone();
    blocked
        .vmcs
        .iter_mut()
        .find(|reg| reg.id == shadow_id)
        .unwrap()
        .value = BLOCKING_BY_NMI;
    assert!(blocked.migrate_virtual_nmis(&destination).is_err());

    let mut foreign = destination.clone();
    foreign.tsc_hz = Some(1);
    let mut loaded = Context::decode(&old.encode().unwrap()).unwrap();
    loaded.migrate_virtual_nmis(&foreign).unwrap();
    assert_eq!(loaded.profile, old.profile);
    loaded.migrate_virtual_nmis(&destination).unwrap();
    loaded
        .admit(old.id, &destination, &public, &emulator)
        .unwrap();
    assert_eq!(loaded.vmcs(pin_id).unwrap(), VIRTUAL_NMIS | NMI_EXITING);
    assert_eq!(loaded.vmcs(entry_id).unwrap(), queued_nmi);
    assert_eq!(loaded.vmcs(shadow_id).unwrap() & BLOCKING_BY_NMI, 0);
}

#[test]
fn deadline_cpu_record_preserves_lvt_arm_and_queued_vectors_without_changing_old_records() {
    use crate::devices::lapic::tsc_deadline::Image;
    let old = context();
    let legacy = old.encode().unwrap();
    assert!(legacy.starts_with(b"RAXHVI02"));
    let loaded = Context::decode(&legacy).unwrap();
    assert!(loaded.deadline.is_none());
    assert_eq!(loaded.encode().unwrap(), legacy);
    let mut current = old;
    current.deadline = Some(Image {
        lvt: 0x40051,
        deadline: u64::MAX,
        pending: [0, 1 << 17, 0, 0],
    });
    let raw = current.encode().unwrap();
    assert!(raw.starts_with(b"RAXHVI03"));
    let decoded = Context::decode(&raw).unwrap();
    assert_eq!(decoded.deadline, current.deadline);
    assert_eq!(decoded.encode().unwrap(), raw);
    for end in 0..raw.len() {
        assert!(Context::decode(&raw[..end]).is_err(), "prefix {end}");
    }
    let mut bad = raw.clone();
    let image = bad.len() - Image::BYTES;
    bad[image..image + 4].copy_from_slice(&0x51u32.to_le_bytes());
    assert!(Context::decode(&bad).is_err());
    let mut trailing = raw;
    trailing.push(0);
    assert!(Context::decode(&trailing).is_err());
}

pub(crate) fn context() -> Context {
    let layout = Layout {
        mask: 7,
        size: 832,
        components: vec![Component {
            bit: 2,
            size: 256,
            offset: 576,
            align64: false,
        }],
        mxcsr_mask: 0xffbf,
    };
    let mut fp = vec![0; 832];
    fp[..2].copy_from_slice(&0x037fu16.to_le_bytes());
    fp[24..28].copy_from_slice(&0x1f80u32.to_le_bytes());
    fp[512..520].copy_from_slice(&3u64.to_le_bytes());
    let profile = Profile {
        identity: Identity {
            maximum_basic: 0x0d,
            maximum_extended: 0x8000_0008,
            vendor: *b"GenuineIntel",
            brand: vec![b' '; 48],
        },
        host: vec![Cpuid {
            leaf: 0,
            subleaf: 0,
            words: [0x0d, 0, 0, 0],
        }],
        xsave: layout,
        capabilities: Capabilities {
            pin: 0xffff_ffff_0000_0000,
            primary: 0xffff_ffff_0000_0000,
            secondary: 0xffff_ffff_0000_0000,
            entry: 0xffff_ffff_0000_0000,
            misc: 0,
        },
        fields: vmcs_candidates(),
        controls: policy_fields()
            .into_iter()
            .map(|id| Register { id, value: 0 })
            .collect(),
        tsc_hz: None,
    };
    let mut context = Context {
        mmio_debug_complete: false,
        deadline: None,
        id: 0,
        registers: register_ids()
            .into_iter()
            .map(|id| Register {
                id,
                value: if id == R::HV_X86_XCR0 as u32 {
                    1
                } else if id == R::HV_X86_RFLAGS as u32 {
                    2
                } else {
                    0
                },
            })
            .collect(),
        vmcs: profile
            .fields
            .iter()
            .map(|&id| Register { id, value: 0 })
            .collect(),
        msrs: MSRS.iter().map(|&id| Register { id, value: 0 }).collect(),
        profile,
        public: X86_64CpuState {
            regs: Default::default(),
            sregs: Default::default(),
        },
        emulator: EmulatorState::default(),
        fp,
        tpr: 0,
        priority_failure: None,
        apic_base: 0xfee0_0900,
        halted: false,
        shutdown: false,
        anchor: 1000,
        guest_tsc: u64::MAX - 10,
        clock: ClockBinding {
            offset: -1011,
            pending: None,
            epoch: None,
        },
        port_input: Default::default(),
        mmio_input: Default::default(),
        request: None,
        output: None,
        output_failure: None,
        execution_failure: None,
        restore_failure: None,
        debug: DebugState {
            enabled: false,
            completed: false,
            failure: None,
        },
    };
    refresh(&mut context);
    context
}

#[test]
fn data_debug_producers_distinguish_legacy_without_changing_the_body() {
    use crate::devices::lapic::tsc_deadline::Image;
    for deadline in [
        None,
        Some(Image {
            lvt: 0,
            deadline: 0,
            pending: [0; 4],
        }),
    ] {
        let mut saved = context();
        saved.deadline = deadline;
        let old = saved.encode().unwrap();
        saved.mmio_debug_complete = true;
        let current = saved.encode().unwrap();
        assert_eq!(current.len(), old.len());
        assert_eq!(&current[8..], &old[8..]);
        assert_eq!(
            &current[..8],
            if deadline.is_some() {
                b"RAXHVI05"
            } else {
                b"RAXHVI04"
            }
        );
        assert!(Context::decode(&current).unwrap().mmio_debug_complete);
        assert!(!Context::decode(&old).unwrap().mmio_debug_complete);
        assert_eq!(Context::decode(&old).unwrap().encode().unwrap(), old);
        assert_eq!(
            Context::decode(&current).unwrap().encode().unwrap(),
            current
        );
        for length in 0..current.len() {
            assert!(
                Context::decode(&current[..length]).is_err(),
                "prefix {length}"
            );
        }
        let mut trailing = current;
        trailing.push(0);
        assert!(Context::decode(&trailing).is_err());
    }
}
fn refresh(context: &mut Context) {
    let (public, emulator) = context.projection().unwrap();
    context.public = public;
    context.emulator = emulator;
}

#[path = "intel_control_projection_tests.rs"]
mod control_projection;

#[test]
fn bounded_cpu_codec_rejects_every_truncation_and_trailing_byte() {
    let saved = context();
    let encoded = saved.encode().unwrap();
    assert_eq!(
        Context::decode(&encoded).unwrap().encode().unwrap(),
        encoded
    );
    for length in 0..encoded.len() {
        assert!(
            Context::decode(&encoded[..length]).is_err(),
            "prefix {length}"
        );
    }
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert!(Context::decode(&trailing).is_err());
    let mut tag = encoded;
    tag[7] = b'9';
    assert!(Context::decode(&tag).is_err());
    assert!(Context::decode(&vec![0; CPU_LIMIT + 9]).is_err());
}

#[test]
fn software_owned_pat_roundtrips_without_sdk_private_vmcs_fields() {
    for pat in [0, 0x0101_0101_0101_0101, 0x0405_0607_0001_0406] {
        let mut saved = context();
        saved.emulator.pat = pat;
        refresh(&mut saved);
        let raw = saved.encode().unwrap();
        assert_eq!(&raw[..8], b"RAXHVI02");
        let loaded = Context::decode(&raw).unwrap();
        assert_eq!(loaded.emulator.pat, pat);
        assert_eq!(loaded.encode().unwrap(), raw);
        for id in [V::VMCS_GUEST_LINK_POINTER, V::VMCS_GUEST_IA32_PAT] {
            assert!(!loaded.profile.fields.contains(&(id as u32)));
        }
    }
    for entry in 0..8 {
        for invalid in [2, 3, 8, 0x80, 0xff] {
            let mut saved = context();
            saved.emulator.pat = u64::from(invalid as u8) << (entry * 8);
            assert!(saved.projection().is_err());
            assert!(saved.encode().is_err());
        }
    }
}

fn legacy_cpu_record(saved: &Context) -> Vec<u8> {
    let mut raw = b"RAXHVI01".to_vec();
    raw.extend(crate::codec::serialize_limited(saved, CPU_LIMIT).unwrap());
    raw
}

fn legacy_cpu_context() -> Context {
    let mut saved = context();
    for (id, value) in [
        (V::VMCS_GUEST_LINK_POINTER, u64::MAX),
        (V::VMCS_GUEST_IA32_PAT, 0),
    ] {
        saved.profile.fields.push(id as u32);
        saved.vmcs.push(Register {
            id: id as u32,
            value,
        });
    }
    saved.profile.fields.sort_unstable();
    saved.vmcs.sort_unstable_by_key(|field| field.id);
    saved
}

#[test]
fn legacy_fixed_pat_migration_preserves_the_architectural_reset_value() {
    let saved = legacy_cpu_context();
    let migrated = Context::decode(&legacy_cpu_record(&saved)).unwrap();
    assert_eq!(
        migrated.emulator.pat,
        crate::isa::x86_64::execute::system::IA32_PAT_RESET
    );
    assert_eq!(migrated.encode().unwrap(), context().encode().unwrap());
    for corruption in 0..6 {
        let mut saved = saved.clone();
        match corruption {
            0 => {
                saved
                    .vmcs
                    .iter_mut()
                    .find(|field| field.id == 0x2800)
                    .unwrap()
                    .value = 0
            }
            1 => {
                saved
                    .vmcs
                    .iter_mut()
                    .find(|field| field.id == 0x2804)
                    .unwrap()
                    .value = 2
            }
            2 => saved.emulator.pat = 0,
            3 => saved.profile.fields.retain(|id| *id != 0x2800),
            4 => saved.vmcs.retain(|field| field.id != 0x2804),
            5 => saved.profile.fields.swap(0, 1),
            _ => unreachable!(),
        }
        assert!(
            Context::decode(&legacy_cpu_record(&saved)).is_err(),
            "corruption {corruption}"
        );
    }
}

#[test]
fn missing_duplicate_reordered_and_foreign_registers_reject() {
    for bank_index in 0..3 {
        for corruption in 0..4 {
            let mut saved = context();
            let bank = match bank_index {
                0 => &mut saved.registers,
                1 => &mut saved.vmcs,
                _ => &mut saved.msrs,
            };
            match corruption {
                0 => {
                    bank.pop();
                }
                1 => bank[1].id = bank[0].id,
                2 => bank.swap(0, 1),
                3 => bank[0].id = u32::MAX,
                _ => unreachable!(),
            }
            assert!(
                saved.validate().is_err(),
                "bank {bank_index} corruption {corruption}"
            );
        }
    }
}

#[test]
fn guest_xcr0_and_public_projection_are_admitted_together() {
    for xcr0 in [0, 2, 4, 5, 8, u64::MAX] {
        let mut saved = context();
        saved
            .registers
            .iter_mut()
            .find(|r| r.id == R::HV_X86_XCR0 as u32)
            .unwrap()
            .value = xcr0;
        assert!(saved.validate().is_err(), "XCR0={xcr0:#x}");
    }
    for xcr0 in [1, 3, 7] {
        let mut saved = context();
        saved
            .registers
            .iter_mut()
            .find(|r| r.id == R::HV_X86_XCR0 as u32)
            .unwrap()
            .value = xcr0;
        assert!(saved.validate().is_ok());
    }
    let mut saved = context();
    saved.public.regs.xmm[15][1] ^= 1;
    assert!(saved.validate().is_err());
    let mut saved = context();
    saved.emulator.fpu.st[7][9] ^= 1;
    assert!(saved.validate().is_err());
    let saved = context();
    let mut profile = saved.profile.clone();
    profile.identity.brand[47] ^= 1;
    assert!(
        saved
            .admit(
                0,
                &profile,
                &CpuState::X86_64(saved.public.clone()),
                &saved.emulator
            )
            .is_err()
    );
    assert!(
        saved
            .admit(
                1,
                &saved.profile,
                &CpuState::X86_64(saved.public.clone()),
                &saved.emulator
            )
            .is_err()
    );
}

#[test]
fn pending_input_and_retained_failure_require_the_exported_request() {
    let mut saved = context();
    let rax = saved.public.regs.rax;
    saved
        .port_input
        .begin(port_io::PendingInput {
            io: port_io::ScalarIo {
                port: 0x3f8,
                size: 1,
                direction: port_io::Direction::In,
            },
            original_rax: rax,
            length: 3,
        })
        .unwrap();
    assert!(saved.validate().is_err());
    saved.request = Some(Packet::PortRead {
        port: 0x3f8,
        size: 1,
    });
    saved.validate().unwrap();
    let reg = saved
        .registers
        .iter_mut()
        .find(|reg| reg.id == R::HV_X86_RAX as u32)
        .unwrap();
    reg.value ^= 1 << 32;
    refresh(&mut saved);
    let rejected_before_completion = saved.validate().is_err();
    saved
        .port_input
        .hold_failure(&[0xa5], "post-reply SDK failure".into());
    let roundtrip = Context::decode(&saved.encode().unwrap()).unwrap();
    assert_eq!(
        roundtrip.port_input.failure(),
        Some("post-reply SDK failure")
    );
    assert_eq!(
        crate::codec::serialize(&roundtrip.port_input).unwrap(),
        crate::codec::serialize(&saved.port_input).unwrap()
    );
    saved.request = Some(Packet::PortRead {
        port: 0x3f9,
        size: 1,
    });
    assert!(saved.validate().is_err());
    assert!(
        rejected_before_completion,
        "port input must retain the stopped accumulator"
    );
}

#[test]
fn pending_xmm_input_roundtrips_with_its_exported_request() {
    let mut encoded = Vec::new();
    for zero_upper in [false, true] {
        for size in [4, 8, 16] {
            let mut saved = context();
            let input = mmio::XmmTransfer {
                index: 15,
                size,
                length: 5,
            };
            saved.mmio_input.begin_xmm(input, zero_upper).unwrap();
            assert!(saved.validate().is_err());
            let address = 0xfee0_0003;
            saved.request = Some(
                Packet::from_exit(&VcpuExit::MmioRead {
                    addr: address,
                    size,
                })
                .unwrap(),
            );
            if size == 16 {
                saved.mmio_debug_complete = false;
                assert!(saved.validate().is_err());
                saved.mmio_debug_complete = true;
                saved.request = Some(Packet::Read { address, size });
                assert!(
                    saved.validate().is_err(),
                    "old packet admitted a 16-byte input"
                );
                saved.request = Some(Packet::XmmRead { address });
            }
            let data =
                &0x1100_ffee_ddcc_bbaa_8877_6655_4433_2211u128.to_le_bytes()[..usize::from(size)];
            saved
                .mmio_input
                .hold_failure(data, "test owner failure".into());
            let bytes = saved.encode().unwrap();
            encoded.push(bytes.clone());
            let loaded = Context::decode(&bytes).unwrap();
            assert_eq!(loaded.encode().unwrap(), bytes);
            assert_eq!(loaded.mmio_input.descriptor(), Some((size, None)));
            assert_eq!(loaded.mmio_input.failure(), Some("test owner failure"));
            saved.request = Some(Packet::Read {
                address: 0xfee0_0000,
                size: 2,
            });
            assert!(saved.validate().is_err());
        }
    }
    for variant in 0..3 {
        assert_ne!(encoded[variant], encoded[variant + 3]);
    }
}

#[test]
fn whole_xmm_output_has_a_distinct_canonical_checkpoint_packet() {
    let mut saved = context();
    let data = 0x1100_ffee_ddcc_bbaa_8877_6655_4433_2211u128.to_le_bytes();
    let address = 0xfee0_0003;
    let packet = Packet::XmmWrite { address, data };
    assert_eq!(Packet::from_exit(&packet.exit()).unwrap(), packet);
    saved.mmio_debug_complete = true;
    saved.output = Some((packet.clone(), 4));
    let encoded = saved.encode().unwrap();
    let restored = Context::decode(&encoded).unwrap();
    assert_eq!(restored.output, Some((packet, 4)));
    saved.mmio_debug_complete = false;
    assert!(saved.validate().is_err());
    saved.mmio_debug_complete = true;
    saved.output = Some((
        Packet::Write {
            address,
            data: data.to_vec(),
        },
        4,
    ));
    assert!(saved.validate().is_err());
}

#[test]
fn pending_ymm_io_roundtrips_only_with_avx_enabled_and_native_provenance() {
    const CR4_OSXSAVE: u64 = 1 << 18;
    let address = 0xfee0_0003;
    let data = std::array::from_fn(|index| index as u8);
    for reading in [false, true] {
        let mut saved = context();
        let packet = if reading {
            saved
                .mmio_input
                .begin_ymm(mmio::YmmTransfer {
                    index: 15,
                    length: 5,
                })
                .unwrap();
            Packet::YmmRead { address }
        } else {
            Packet::YmmWrite { address, data }
        };
        assert_eq!(Packet::from_exit(&packet.exit()).unwrap(), packet);
        if reading {
            saved.request = Some(packet);
        } else {
            saved.output = Some((packet, 5));
        }
        for (provenance, osxsave, xcr0) in [
            (false, true, 7),
            (true, false, 7),
            (true, true, 3),
            (true, true, 7),
        ] {
            saved.mmio_debug_complete = provenance;
            saved
                .vmcs
                .iter_mut()
                .find(|entry| entry.id == V::VMCS_GUEST_CR4 as u32)
                .unwrap()
                .value = if osxsave { CR4_OSXSAVE } else { 0 };
            saved
                .registers
                .iter_mut()
                .find(|entry| entry.id == R::HV_X86_XCR0 as u32)
                .unwrap()
                .value = xcr0;
            refresh(&mut saved);
            assert_eq!(saved.validate().is_ok(), provenance && osxsave && xcr0 == 7);
        }
        let bytes = saved.encode().unwrap();
        let loaded = Context::decode(&bytes).unwrap();
        assert_eq!(loaded.encode().unwrap(), bytes);
        assert_eq!(loaded.request, saved.request);
        assert_eq!(loaded.output, saved.output);
        if reading {
            saved.request = Some(Packet::Read {
                address,
                size: mmio::YMM_BYTES,
            });
        } else {
            saved.output = Some((
                Packet::Write {
                    address,
                    data: data.to_vec(),
                },
                5,
            ));
        }
        assert!(saved.validate().is_err());
    }
}

#[test]
fn pending_mxcsr_load_requires_matching_native_controls_and_mask() {
    for vex in [false, true] {
        let mut saved = context();
        saved.mmio_debug_complete = true;
        for field in &mut saved.vmcs {
            if field.id == V::VMCS_GUEST_CR0 as u32 {
                field.value |= 1;
            } else if field.id == V::VMCS_GUEST_CR4 as u32 {
                field.value |= (1 << 9) | (1 << 18);
            }
        }
        saved
            .registers
            .iter_mut()
            .find(|entry| entry.id == R::HV_X86_XCR0 as u32)
            .unwrap()
            .value = 7;
        refresh(&mut saved);
        let mask = saved.profile.xsave.mxcsr_mask;
        saved.mmio_input.begin_mxcsr(4, vex, mask, 0x1001).unwrap();
        saved.request = Some(Packet::Read {
            address: 0xfee0_0000,
            size: 4,
        });
        let encoded = saved.encode().unwrap();
        let decoded = Context::decode(&encoded).unwrap();
        assert_eq!(decoded.encode().unwrap(), encoded);
        assert_eq!(decoded.mmio_input.captured_mxcsr(), Some((vex, mask)));

        let public = CpuState::X86_64(decoded.public.clone());
        let mut wider = decoded.profile.clone();
        wider.xsave.mxcsr_mask |= 1 << 6;
        decoded
            .admit(0, &wider, &public, &decoded.emulator)
            .unwrap();
        let mut recaptured = decoded.clone();
        recaptured.profile = wider;
        let recaptured = Context::decode(&recaptured.encode().unwrap()).unwrap();
        assert_eq!(recaptured.mmio_input.captured_mxcsr(), Some((vex, mask)));
        assert!(
            recaptured
                .admit(0, &decoded.profile, &public, &decoded.emulator)
                .is_err()
        );
        let mut different = recaptured.profile.clone();
        different.host[0].words[0] ^= 1;
        assert!(
            decoded
                .admit(0, &different, &public, &decoded.emulator)
                .is_err()
        );

        let mut invalid = saved.clone();
        invalid.mmio_debug_complete = false;
        assert!(invalid.validate().is_err());
        invalid = saved.clone();
        invalid.profile.xsave.mxcsr_mask ^= 1;
        assert!(invalid.validate().is_err());
        invalid = saved.clone();
        for field in &mut invalid.vmcs {
            if field.id == V::VMCS_GUEST_CR4 as u32 {
                field.value &= !(if vex { 1 << 18 } else { 1 << 9 });
            }
        }
        refresh(&mut invalid);
        assert!(invalid.validate().is_err());
        saved.request = Some(Packet::Read {
            address: 0xfee0_0000,
            size: 2,
        });
        assert!(saved.validate().is_err());
    }
}

#[test]
fn untrusted_mmio_register_parts_and_output_continuations_reject() {
    for part in [
        mmio::RegisterPart {
            index: 16,
            bits: 64,
            shift: 0,
        },
        mmio::RegisterPart {
            index: 4,
            bits: 8,
            shift: 8,
        },
        mmio::RegisterPart {
            index: 0,
            bits: 32,
            shift: 8,
        },
        mmio::RegisterPart {
            index: 0,
            bits: 0,
            shift: 0,
        },
    ] {
        assert!(!part.valid());
    }
    for (packet, length) in [
        (
            Packet::PortWrite {
                port: 1,
                data: vec![0; 8],
            },
            1,
        ),
        (
            Packet::Write {
                address: u64::MAX,
                data: vec![1],
            },
            1,
        ),
        (Packet::PortRead { port: 1, size: 1 }, 1),
        (
            Packet::PortWrite {
                port: 1,
                data: vec![1],
            },
            16,
        ),
    ] {
        let mut saved = context();
        saved.output = Some((packet, length));
        assert!(saved.validate().is_err());
    }
}

#[test]
fn stopped_port_output_preserves_its_accumulator_bytes() {
    const RAX: u64 = 0x1234_5678_9abc_def0;
    let mut mismatches = Vec::new();
    for size in [1, 2, 4] {
        let mut saved = context();
        saved
            .registers
            .iter_mut()
            .find(|reg| reg.id == R::HV_X86_RAX as u32)
            .unwrap()
            .value = RAX;
        refresh(&mut saved);
        let port = 0x3f8;
        let data = RAX.to_le_bytes()[..size].to_vec();
        saved.output = Some((Packet::PortWrite { port, data }, 1));
        let original = saved.encode().unwrap();
        assert_eq!(
            Context::decode(&original).unwrap().encode().unwrap(),
            original
        );

        for changed_byte in 0..size {
            let mut changed = saved.clone();
            let Some((Packet::PortWrite { data, .. }, _)) = &mut changed.output else {
                unreachable!()
            };
            data[changed_byte] ^= 0x80;
            let mut bytes = CPU_TAG.to_vec();
            bytes.extend(crate::codec::serialize_limited(&changed, CPU_LIMIT).unwrap());
            let capture_rejects = changed.encode().is_err();
            let decode_rejects = Context::decode(&bytes).is_err();
            if !capture_rejects || !decode_rejects {
                mismatches.push((size, changed_byte, capture_rejects, decode_rejects));
            }
        }
        let mut unrelated = saved.clone();
        unrelated
            .registers
            .iter_mut()
            .find(|reg| reg.id == R::HV_X86_RAX as u32)
            .unwrap()
            .value ^= 1 << 48;
        refresh(&mut unrelated);
        assert!(unrelated.encode().is_ok());
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

#[test]
fn shared_codec_preserves_irq_order_and_rejects_ambiguous_mappings() {
    let saved = GlobalContext {
        configured_topology: false,
        cpus: 4,
        ram_size: 4096,
        regions: vec![(0, 4096), (0x8000, 4096)],
        fixed_holes: vec![(0xfee0_0000, 4096)],
        pending_irqs: vec![33, 17, 44],
        resume_clock: None,
        anchor: 0,
    };
    let raw = saved.encode().unwrap();
    let loaded = GlobalContext::decode(&raw).unwrap();
    assert_eq!(loaded.pending_irqs, [33, 17, 44]);
    assert!(loaded.require_controller_owned_irqs().is_err());
    let mut controller_owned = loaded.clone();
    controller_owned.pending_irqs.clear();
    assert!(controller_owned.require_controller_owned_irqs().is_ok());
    let empty_raw = controller_owned.encode().unwrap();
    assert_eq!(
        GlobalContext::decode(&empty_raw).unwrap().encode().unwrap(),
        empty_raw
    );
    assert_eq!(loaded.regions, saved.regions);
    for corruption in 0..5 {
        let mut saved = saved.clone();
        match corruption {
            0 => saved.cpus = 0,
            1 => saved.regions[1] = (4095, 4096),
            2 => saved.regions[1] = (u64::MAX, 1),
            3 => saved.pending_irqs.push(33),
            4 => saved.fixed_holes[0].1 = 0,
            _ => unreachable!(),
        }
        assert!(saved.encode().is_err());
    }
    let mut trailing = raw.clone();
    trailing.push(0);
    assert!(GlobalContext::decode(&trailing).is_err());
    for length in 0..raw.len() {
        assert!(GlobalContext::decode(&raw[..length]).is_err());
    }
}

#[test]
fn mmio_input_extension_must_match_the_encoded_transfer_and_destination() {
    for (size, bits, shift, extension, valid) in [
        (8, 8, 0, mmio::Extension::Plain, false),
        (1, 8, 0, mmio::Extension::Zero, false),
        (1, 16, 8, mmio::Extension::Signed, false),
        (8, 64, 0, mmio::Extension::Signed, false),
        (1, 8, 8, mmio::Extension::Plain, true),
        (4, 32, 0, mmio::Extension::Plain, true),
        (1, 64, 0, mmio::Extension::Signed, true),
        (2, 32, 0, mmio::Extension::Zero, true),
    ] {
        let input = mmio::Input {
            destination: mmio::RegisterPart {
                index: 0,
                bits,
                shift,
            },
            original: 0,
            size,
            extension,
            length: 3,
        };
        assert_eq!(
            input.validate().is_ok(),
            valid,
            "size={size} bits={bits} shift={shift} extension={extension:?}"
        );
        assert_eq!(mmio::InputState::default().begin(input).is_ok(), valid);
    }
}

#[test]
fn clock_binding_distinguishes_running_and_pending_domains_and_rejects_incoherent_points() {
    for (binding, anchor, expected) in [
        (
            ClockBinding {
                offset: -1,
                pending: None,
                epoch: None,
            },
            0,
            u64::MAX,
        ),
        (
            ClockBinding {
                offset: 9,
                pending: Some((7, false)),
                epoch: Some(10),
            },
            20,
            7,
        ),
        (
            ClockBinding {
                offset: 9,
                pending: Some((7, true)),
                epoch: None,
            },
            20,
            7,
        ),
        (
            ClockBinding {
                offset: 9,
                pending: Some((7, true)),
                epoch: Some(10),
            },
            20,
            17,
        ),
    ] {
        assert_eq!(binding.at(anchor), expected);
    }
    let mut saved = context();
    saved.clock.offset ^= 1;
    assert!(saved.validate().is_err());
}

#[test]
fn shared_ram_layout_version_preserves_legacy_low_memory_and_rejects_large_flat_records() {
    for bytes in [4096, 3 << 30, (3 << 30) + 4096, 4 << 30, 64 << 30] {
        let saved = GlobalContext {
            configured_topology: false,
            cpus: 1,
            ram_size: bytes,
            regions: vec![(0, bytes + (4 << 30))],
            fixed_holes: vec![],
            pending_irqs: vec![],
            resume_clock: None,
            anchor: 0,
        };
        let raw = saved.encode().unwrap();
        assert_eq!(&raw[..8], b"RAXHVG02");
        assert_eq!(GlobalContext::decode(&raw).unwrap().ram_size, bytes);
        let mut legacy = raw;
        legacy[..8].copy_from_slice(b"RAXHVG01");
        assert_eq!(GlobalContext::decode(&legacy).is_ok(), bytes <= 3 << 30);
    }
}

#[test]
fn shared_cpuid_policy_is_versioned_without_changing_legacy_record_bodies() {
    for count in [1, 2, 4, 65, 255] {
        let mut saved = GlobalContext {
            configured_topology: false,
            cpus: count,
            ram_size: 4096,
            regions: vec![(0, 4096)],
            fixed_holes: vec![],
            pending_irqs: vec![],
            resume_clock: Some(123),
            anchor: 456,
        };
        let legacy = saved.encode().unwrap();
        assert_eq!(&legacy[..8], b"RAXHVG02");
        saved.configured_topology = true;
        let configured = saved.encode().unwrap();
        assert_eq!(&configured[..8], b"RAXHVG03");
        assert_eq!(configured[8..], legacy[8..]);
        for (raw, expected) in [(&legacy, false), (&configured, true)] {
            let loaded = GlobalContext::decode(raw).unwrap();
            assert_eq!(loaded.configured_topology, expected);
            assert_eq!(loaded.encode().unwrap(), *raw);
            for length in 0..raw.len() {
                assert!(GlobalContext::decode(&raw[..length]).is_err());
            }
            let mut trailing = raw.clone();
            trailing.push(0);
            assert!(GlobalContext::decode(&trailing).is_err());
        }
        let mut oldest = legacy;
        oldest[..8].copy_from_slice(b"RAXHVG01");
        assert!(!GlobalContext::decode(&oldest).unwrap().configured_topology);
        oldest[..8].copy_from_slice(b"RAXHVG04");
        assert!(GlobalContext::decode(&oldest).is_err());
    }
}

#[test]
fn pending_native_request_preserves_cmpxchg16b_and_rejects_wrong_widths() {
    use crate::devices::bus::MmioRmwOp;

    let operation = MmioRmwOp::CompareExchange16B {
        expected: 0x0000000123456789_fedcba9876543210,
        replacement: 0xf0123456789abcde_00000123456789ab,
    };
    let address = 0xfee0_0000;
    let exit = VcpuExit::MmioRmw {
        addr: address,
        size: 16,
        operation,
    };
    let packet = Packet::from_exit(&exit).unwrap();
    packet.validate().unwrap();
    let bytes = crate::codec::serialize(&packet).unwrap();
    let decoded: Packet = crate::codec::deserialize_strict(&bytes).unwrap();
    assert_eq!(decoded, packet);
    assert_eq!(Packet::from_exit(&decoded.exit()).unwrap(), packet);
    for bad in [
        Packet::Rmw {
            address,
            size: 8,
            operation,
        },
        Packet::Rmw {
            address: address + 8,
            size: 16,
            operation,
        },
        Packet::Rmw {
            address,
            size: 16,
            operation: MmioRmwOp::Not,
        },
        Packet::Read { address, size: 16 },
        Packet::Write {
            address,
            data: vec![0; 16],
        },
    ] {
        assert!(bad.validate().is_err());
    }
}

struct Code<'a>(&'a [u8]);
impl PhysicalMemory for Code<'_> {
    fn contains_ram(&self, address: u64, length: usize) -> bool {
        address < self.0.len() as u64 && length <= self.0.len() - address as usize
    }

    fn read_physical(&mut self, address: u64, data: &mut [u8]) -> std::result::Result<(), String> {
        if !self.contains_ram(address, data.len()) {
            return Err("address is outside instruction RAM".into());
        }
        let start = address as usize;
        data.copy_from_slice(&self.0[start..start + data.len()]);
        Ok(())
    }
}

#[test]
fn pending_scalar_mmio_operations_require_original_cpu_boundary() {
    const DEVICE: u64 = 0x8000;
    const FLAGS: u64 = 0x8d7;
    const RAX: u64 = 0x0044_3355_1122_8899;
    const RDX: u64 = 0x1234_5678_ffff_ffff;
    let planner = mmio::Context {
        registers: [RAX, 0, RDX, 0, 0, 0, 0, DEVICE, 0, 0, 0, 0, 0, 0, 0, 0],
        segments: [0; 6],
        code_bits: 32,
        rip: 0,
        rflags: FLAGS,
        paging: Paging {
            cr0: 1,
            cr3: 0,
            cr4: 0,
            efer: 0,
            pdpte: [0; 4],
            physical_bits: 48,
        },
        bit_count: mmio::BitCountDecoding::default(),
    };
    let exit = mmio::ExitRecord {
        qualification: 0x181,
        linear: DEVICE,
        physical: DEVICE,
        vectoring_information: 0,
    };
    let mut mismatches = Vec::new();
    for (name, bytes) in [
        ("ADD", &[0x03, 0x07][..]),
        ("MUL", &[0xf7, 0x27][..]),
        ("MULX", &[0xc4, 0xe2, 0x73, 0xf6, 0x07][..]),
        ("CMP", &[0x3b, 0x07][..]),
        ("MOV_AH", &[0x8a, 0x27][..]),
        ("DIV8", &[0xf6, 0x37][..]),
        ("DIV32", &[0xf7, 0x37][..]),
        ("XCHG", &[0x87, 0x07][..]),
        ("CMPXCHG8B", &[0x0f, 0xc7, 0x0f][..]),
    ] {
        let mut exit = exit;
        if matches!(name, "XCHG" | "CMPXCHG8B") {
            exit.qualification |= 2;
        }
        let plan = mmio::prepare(&planner, &mut Code(bytes), exit).unwrap();
        let mut before = context();
        match plan.action {
            mmio::Action::AluRead(input) => before.mmio_input.begin_alu_read(input).unwrap(),
            mmio::Action::Read(input) => before.mmio_input.begin(input).unwrap(),
            mmio::Action::Divide(input) => before.mmio_input.begin_divide(input, 0).unwrap(),
            mmio::Action::Rmw(input) => before.mmio_input.begin_rmw(input).unwrap(),
            _ => panic!("{name}: expected a scalar MMIO operation"),
        }
        let (size, operation) = before.mmio_input.descriptor().unwrap();
        before.request = Some(match operation {
            Some(operation) => Packet::Rmw {
                address: DEVICE,
                size,
                operation,
            },
            None => Packet::Read {
                address: DEVICE,
                size,
            },
        });
        for (id, value) in [
            (V::VMCS_GUEST_CR0, 1),
            (V::VMCS_GUEST_CS_ACCESS_RIGHTS, 0x409b),
        ] {
            before
                .vmcs
                .iter_mut()
                .find(|field| field.id == id as u32)
                .unwrap()
                .value = value;
        }
        for (reg, value) in [
            (R::HV_X86_RAX, RAX),
            (R::HV_X86_RDX, RDX),
            (R::HV_X86_RDI, DEVICE),
            (R::HV_X86_RFLAGS, FLAGS),
        ] {
            before
                .registers
                .iter_mut()
                .find(|field| field.id == reg as u32)
                .unwrap()
                .value = value;
        }
        refresh(&mut before);
        let original = before.encode().unwrap();
        assert_eq!(
            Context::decode(&original).unwrap().encode().unwrap(),
            original
        );

        for (reg, rejected) in [
            (
                R::HV_X86_RFLAGS,
                !matches!(name, "MOV_AH" | "DIV8" | "DIV32"),
            ),
            (R::HV_X86_RAX, name != "CMP"),
            (
                R::HV_X86_RDX,
                matches!(name, "MUL" | "MULX" | "DIV32" | "CMPXCHG8B"),
            ),
            (R::HV_X86_RBX, name == "CMPXCHG8B"),
            (R::HV_X86_RCX, name == "CMPXCHG8B"),
            (R::HV_X86_RSI, false),
        ] {
            let mut changed = before.clone();
            changed
                .registers
                .iter_mut()
                .find(|field| field.id == reg as u32)
                .unwrap()
                .value ^= 1 << 6;
            refresh(&mut changed);
            let mut bytes = CPU_TAG.to_vec();
            bytes.extend(crate::codec::serialize_limited(&changed, CPU_LIMIT).unwrap());
            let captured_rejects = changed.encode().is_err();
            let decoding_rejects = Context::decode(&bytes).is_err();
            if (captured_rejects, decoding_rejects) != (rejected, rejected) {
                mismatches.push((name, reg as u32, captured_rejects, decoding_rejects));
            }
        }
        let mut failed = before.clone();
        failed.mmio_input.hold_failure(
            &vec![0; usize::from(size)],
            "native register setter failed".into(),
        );
        failed
            .registers
            .iter_mut()
            .find(|reg| reg.id == R::HV_X86_RAX as u32)
            .unwrap()
            .value ^= 1;
        refresh(&mut failed);
        let bytes = failed.encode().unwrap();
        let decoded = Context::decode(&bytes).unwrap();
        assert_eq!(
            decoded.mmio_input.failure(),
            Some("native register setter failed")
        );
        assert!(decoded.mmio_input.ready().is_err());
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}

#[test]
fn pending_vector_inputs_require_the_saved_cpu_boundary() {
    const DEVICE: u64 = 0x8000;
    const RAX: u64 = 0x0044_3355_1122_8899;
    const RDX: u64 = 0x1234_5678_ffff_ffff;
    const FLAGS: u64 = 0x8d7;
    const XMM1: [u8; 16] = [0x7d; 16];
    let planner = mmio::Context {
        registers: [RAX, 0, RDX, 0, 0, 0, 0, DEVICE, 0, 0, 0, 0, 0, 0, 0, 0],
        segments: [0; 6],
        code_bits: 32,
        rip: 0,
        rflags: FLAGS,
        paging: Paging {
            cr0: 1,
            cr3: 0,
            cr4: 0,
            efer: 0,
            pdpte: [0; 4],
            physical_bits: 48,
        },
        bit_count: mmio::BitCountDecoding::default(),
    };
    let exit = mmio::ExitRecord {
        qualification: 0x181,
        linear: DEVICE,
        physical: DEVICE,
        vectoring_information: 0,
    };
    let mut mismatches = Vec::new();
    for (name, bytes, register, changed_vector) in [
        ("MOVHPS", &[0x0f, 0x16, 0x0f][..], None, true),
        ("PADDB", &[0x66, 0x0f, 0xfc, 0x0f][..], None, true),
        (
            "PTEST",
            &[0x66, 0x0f, 0x38, 0x17, 0x0f][..],
            Some(R::HV_X86_RFLAGS),
            false,
        ),
        (
            "PCMPESTRI",
            &[0x66, 0x0f, 0x3a, 0x61, 0x0f, 0][..],
            Some(R::HV_X86_RDX),
            false,
        ),
        (
            "PCMPISTRI",
            &[0x66, 0x0f, 0x3a, 0x63, 0x0f, 0][..],
            Some(R::HV_X86_RFLAGS),
            false,
        ),
    ] {
        let plan = mmio::prepare(&planner, &mut Code(bytes), exit).unwrap();
        let mut saved = context();
        saved.mmio_debug_complete = true;
        saved.fp = saved
            .profile
            .xsave
            .overlay_xmm(&saved.fp, 1, XMM1, false)
            .unwrap();
        for (id, value) in [
            (V::VMCS_GUEST_CR0, 1),
            (V::VMCS_GUEST_CS_ACCESS_RIGHTS, 0x409b),
        ] {
            saved
                .vmcs
                .iter_mut()
                .find(|field| field.id == id as u32)
                .unwrap()
                .value = value;
        }
        for (id, value) in [
            (R::HV_X86_RAX, RAX),
            (R::HV_X86_RDX, RDX),
            (R::HV_X86_RDI, DEVICE),
            (R::HV_X86_RFLAGS, FLAGS),
        ] {
            saved
                .registers
                .iter_mut()
                .find(|field| field.id == id as u32)
                .unwrap()
                .value = value;
        }
        let mut left = [0; 32];
        left[..16].copy_from_slice(&XMM1);
        match plan.action {
            mmio::Action::XmmLaneRead {
                transfer,
                source: 1,
                zero_upper: false,
            } => saved
                .mmio_input
                .begin_xmm_lane(transfer, transfer.lane.preserved().bytes(&XMM1), false)
                .unwrap(),
            mmio::Action::VectorLogic { input, source: 1 } => {
                saved.mmio_input.begin_vector_logic(input, left).unwrap();
            }
            mmio::Action::VectorBitTest { input, source: 1 } => {
                saved.mmio_input.begin_vector_bit_test(input, left).unwrap();
            }
            mmio::Action::PackedString { input, source: 1 } => {
                saved.mmio_input.begin_packed_string(input, XMM1).unwrap();
            }
            _ => panic!("{name}: expected native vector input"),
        }
        let (size, operation) = saved.mmio_input.descriptor().unwrap();
        assert!(operation.is_none());
        saved.request =
            Some(Packet::from_exit(&VcpuExit::MmioRead { addr: DEVICE, size }).unwrap());
        refresh(&mut saved);
        let encoded = saved.encode().unwrap();
        assert_eq!(
            Context::decode(&encoded).unwrap().encode().unwrap(),
            encoded
        );
        if changed_vector {
            saved.fp = saved
                .profile
                .xsave
                .overlay_xmm(&saved.fp, 1, [0x9a; 16], false)
                .unwrap();
        }
        if let Some(id) = register {
            saved
                .registers
                .iter_mut()
                .find(|field| field.id == id as u32)
                .unwrap()
                .value ^= 1;
        }
        refresh(&mut saved);
        if saved.validate().is_ok() {
            mismatches.push(name);
        }
        // An SDK error during completion may follow an actual register write.
        saved
            .mmio_input
            .hold_failure(&[0; 16][..usize::from(size)], "terminal completion".into());
        let terminal = saved.encode().unwrap();
        assert_eq!(
            Context::decode(&terminal).unwrap().encode().unwrap(),
            terminal
        );
    }
    assert!(
        mismatches.is_empty(),
        "admitted mismatched inputs: {mismatches:?}"
    );
}
