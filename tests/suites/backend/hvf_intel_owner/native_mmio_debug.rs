//! Real RAX completion/checkpoint paths backed by deterministic SDK storage.
//! These tests do not execute native guest instructions or deliver a real #DB.
use super::*;
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

pub(super) fn seeded(
    code: &[u8],
    qualification: u64,
    btf: bool,
) -> (Box<dyn rax::backend::Vm>, GuestMemoryWrapper, Box<dyn VCpu>) {
    let (vm, memory) = fixture();
    memory
        .memory()
        .write_slice(code, GuestAddress(0x100))
        .unwrap();
    for (address, entry) in [
        (0x1000, 0x2003u64),
        (0x2000, 0x3003),
        (0x2018, 0x3003),
        (0x3000, 0x83),
        (0x3fb8, 0xfee0_0083),
    ] {
        memory
            .memory()
            .write_slice(&entry.to_le_bytes(), GuestAddress(address))
            .unwrap();
    }
    let cpu = vm
        .create_vcpu(0, Arc::new(memory.memory().clone()))
        .unwrap();
    {
        let mut sdk = SDK.lock().unwrap();
        let native = sdk.cpus.values_mut().next().unwrap();
        native.registers.insert(0, 0x100);
        native.registers.insert(1, 0x1_0302); // EPT-saved RF, guest TF and IF.
        native.registers.insert(2, 2); // RAX.
        native.registers.insert(5, 0xfee0_0000); // RBX.
        for (register, field, value) in [
            (36, 0x6800, 0x8000_0021),
            (39, 0x6802, 0x1000),
            (40, 0x6804, 0x20),
        ] {
            native.registers.insert(register, value);
            native.vmcs.insert(field, value);
        }
        native.vmcs.insert(0x2806, 0x500);
        native.vmcs.insert(0x2802, if btf { 2 } else { 0 });
        *native.vmcs.entry(0x4012).or_default() |= 1 << 9;
        native.vmcs.insert(0x6400, qualification);
        native.vmcs.insert(0x640a, 0xfee0_0000);
        native.vmcs.insert(0x2400, 0xfee0_0000);
        native.exits.push_back(48);
    }
    (vm, memory, cpu)
}

fn entries() -> usize {
    SDK.lock()
        .unwrap()
        .trace
        .iter()
        .filter(|call| call.starts_with("run:"))
        .count()
}

fn complete(cpu: &mut dyn VCpu, exit: &VcpuExit) {
    if matches!(exit, VcpuExit::MmioWrite { .. }) {
        cpu.complete_io_out().unwrap();
    } else {
        cpu.complete_io_in(&5u64.to_le_bytes());
    }
    cpu.io_completion_result().unwrap();
}

pub(super) fn host_step(cpu: &mut dyn VCpu, enabled: bool) {
    #[cfg(feature = "debug")]
    cpu.set_single_step(enabled);
    #[cfg(not(feature = "debug"))]
    {
        let _ = cpu;
        assert!(!enabled);
    }
}

#[test]
fn mxcsr_mmio_reads_writes_and_faults_preserve_the_stopped_owner_boundary() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let address = 0xfee0_0000;
    for (code, store) in [
        (&[0x0f, 0xae, 0x13][..], false),
        (&[0x0f, 0xae, 0x1b][..], true),
        (&[0xc5, 0xf8, 0xae, 0x13][..], false),
        (&[0xc5, 0xf8, 0xae, 0x1b][..], true),
    ] {
        let qualification = if store { 0x182 } else { 0x181 };
        for reserved in [false, true]
            .into_iter()
            .filter(|&reserved| !store || !reserved)
        {
            for restore in [false, true] {
                let (mut vm, mut memory, mut cpu) = seeded(code, qualification, false);
                let mut expected_fp = {
                    let mut sdk = SDK.lock().unwrap();
                    let native = sdk.cpus.values_mut().next().unwrap();
                    native.registers.insert(1, 0x1_0202);
                    native.registers.insert(41, address);
                    native.registers.insert(50, 7);
                    native.vmcs.insert(0x681a, 0x3_0401);
                    let cr4 = 0x20 | (1 << 9) | (1 << 18);
                    native.registers.insert(40, cr4);
                    native.vmcs.insert(0x6804, cr4);
                    native.fpstate[24..28].copy_from_slice(&0x3f80u32.to_le_bytes());
                    native.fpstate[512] |= 7;
                    native.fpstate[160..416].fill(0x31);
                    native.fpstate[576..832].fill(0x76);
                    native.fpstate.clone()
                };
                let validate_exit = |exit| {
                    if store {
                        assert!(matches!(exit, VcpuExit::MmioWrite { addr, data }
                            if addr == address && data == 0x3f80u32.to_le_bytes()));
                    } else {
                        assert!(matches!(exit, VcpuExit::MmioRead { addr, size: 4 }
                            if addr == address));
                    }
                };
                validate_exit(cpu.run().unwrap());
                if restore {
                    let boundary = vm.checkpoint_boundary().unwrap();
                    let (public, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
                    drop(boundary);
                    drop(cpu);
                    drop(vm);
                    drop(memory);
                    (vm, memory, cpu) = seeded(&[0xf4], qualification, false);
                    cpu.restore_checkpoint_context(
                        &public.state,
                        &public.emulator,
                        private.as_ref(),
                    )
                    .unwrap();
                    let before = entries();
                    validate_exit(cpu.run().unwrap());
                    assert_eq!(entries(), before);
                }
                if store {
                    cpu.complete_io_out().unwrap();
                } else {
                    let value = if reserved { 0x8000_1f80u32 } else { 0x5f80 };
                    cpu.complete_io_in(&value.to_le_bytes());
                    if !reserved {
                        expected_fp[24..28].copy_from_slice(&value.to_le_bytes());
                    }
                }
                cpu.io_completion_result().unwrap();
                {
                    let sdk = SDK.lock().unwrap();
                    let native = sdk.cpus.values().next().unwrap();
                    assert_eq!(native.fpstate, expected_fp);
                    if reserved {
                        assert_eq!(native.registers[&0], 0x100);
                        assert_eq!(native.registers[&1], 0x1_0202);
                        assert_eq!(native.vmcs[&0x4016], 0x8000_0b0d);
                        assert_eq!(native.vmcs[&0x4018], 0);
                        assert_eq!(native.vmcs.get(&0x6822).copied().unwrap_or(0), 0);
                    } else {
                        assert_eq!(native.registers[&0], 0x100 + code.len() as u64);
                        assert_eq!(native.registers[&1], 0x202);
                        assert_eq!(native.vmcs.get(&0x4016).copied().unwrap_or(0), 0);
                        assert_eq!(native.vmcs[&0x6822], 0x1001);
                    }
                }
                drop(cpu);
                drop(vm);
                drop(memory);
            }
        }
    }
}

#[test]
fn f16c_pending_io_restores_and_retires_with_the_saved_fp_state() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let half = [0x7c01u16, 0x3c01, 0x8000, 1, 0x7c00, 0xfc00, 0x4000, 0];
    let single = [
        0x7fc0_2000u32,
        0x3f80_2000,
        0x8000_0000,
        0x3380_0000,
        0x7f80_0000,
        0xff80_0000,
        0x4000_0000,
        0,
    ];
    let mut stored_half = half;
    stored_half[0] = 0x7e01;
    let mut source = single;
    source[0] = 0x7f80_2000;
    source[1] = 0x3f80_1000;
    for wide in [false, true] {
        let l = if wide { 0x7d } else { 0x79 };
        let lanes = if wide { 8 } else { 4 };
        let input: Vec<u8> = half[..lanes]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let output: Vec<u8> = stored_half[..lanes]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        for store in [false, true] {
            let code: &[u8] = if store {
                &[0xc4, 0xe3, l, 0x1d, 0x03, 0x04]
            } else {
                &[0xc4, 0xe2, l, 0x13, 0x03]
            };
            let qualification = if store { 0x182 } else { 0x181 };
            let (vm, _memory, mut cpu) = seeded(code, qualification, false);
            let initial = {
                let mut sdk = SDK.lock().unwrap();
                let native = sdk.cpus.values_mut().next().unwrap();
                let cr4 = 0x20 | (1 << 10) | (1 << 18);
                native.registers.insert(40, cr4);
                native.vmcs.insert(0x6804, cr4);
                native.registers.insert(50, 7);
                native.fpstate[512] |= 7;
                native.fpstate[24..28].copy_from_slice(&0x5f80u32.to_le_bytes());
                for (word, bytes) in source[..4]
                    .iter()
                    .zip(native.fpstate[160..176].chunks_exact_mut(4))
                {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
                for (word, bytes) in source[4..]
                    .iter()
                    .zip(native.fpstate[576..592].chunks_exact_mut(4))
                {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
                native.fpstate.clone()
            };
            let check_exit = |exit| match exit {
                VcpuExit::MmioRead {
                    addr: 0xfee0_0000,
                    size,
                } if !store => {
                    assert_eq!(usize::from(size), input.len());
                }
                VcpuExit::MmioWrite {
                    addr: 0xfee0_0000,
                    data,
                } if store => assert_eq!(data, output),
                other => panic!("unexpected {other:?}"),
            };
            check_exit(cpu.run().unwrap());
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
            assert_eq!(saved.state.pc(), 0x100);
            drop(boundary);
            drop(cpu);
            drop(vm);

            let (_vm, _memory, mut cpu) = seeded(&[0xf4], qualification, false);
            cpu.restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
                .unwrap();
            let before = entries();
            check_exit(cpu.run().unwrap());
            assert_eq!(entries(), before);
            assert_eq!(
                SDK.lock().unwrap().cpus.values().next().unwrap().fpstate,
                initial
            );
            if store {
                cpu.complete_io_out().unwrap();
            } else {
                cpu.complete_io_in(&input);
            }
            cpu.io_completion_result().unwrap();
            let mut expected = initial;
            let mxcsr: u32 = if store { 0x5fa1 } else { 0x5f81 };
            expected[24..28].copy_from_slice(&mxcsr.to_le_bytes());
            if !store {
                for (word, bytes) in single[..4]
                    .iter()
                    .zip(expected[160..176].chunks_exact_mut(4))
                {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
                if wide {
                    for (word, bytes) in single[4..]
                        .iter()
                        .zip(expected[576..592].chunks_exact_mut(4))
                    {
                        bytes.copy_from_slice(&word.to_le_bytes());
                    }
                } else {
                    expected[576..592].fill(0);
                }
            }
            let sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values().next().unwrap();
            assert_eq!(native.fpstate, expected);
            assert_eq!(native.registers[&0], 0x100 + code.len() as u64);
        }
    }
}

#[test]
fn packed_i32_pending_input_rebinds_xsave_and_precise_fault_delivery() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let single_input = [
        0x3fc0_0000u32,
        0xbfc0_0000,
        0x7fc0_0000,
        1,
        0x4eff_ffff,
        0xcf00_0000,
        0x4f00_0000,
        0x4040_0000,
    ]
    .map(u32::to_le_bytes)
    .concat();
    let single_result = [1i32, -2, i32::MIN, 0, 2_147_483_520, i32::MIN, i32::MIN, 3]
        .map(i32::to_le_bytes)
        .concat();
    let double_input = [1.5f64, f64::NAN, 2_147_483_647.5, -2_147_483_648.5]
        .map(f64::to_le_bytes)
        .concat();
    let double_result = [1i32, i32::MIN, i32::MAX, i32::MIN]
        .map(i32::to_le_bytes)
        .concat();
    for (form, code, width, double) in [
        (0, [0x66, 0x0f, 0x5b, 0x03], 16, false),
        (1, [0xc5, 0xf9, 0x5b, 0x03], 16, false),
        (2, [0xc5, 0xfd, 0x5b, 0x03], 32, false),
        (0, [0xf2, 0x0f, 0xe6, 0x03], 16, true),
        (1, [0xc5, 0xfb, 0xe6, 0x03], 16, true),
        (1, [0xc5, 0xff, 0xe6, 0x03], 32, true),
    ] {
        let (input, result) = if double {
            (&double_input, &double_result)
        } else {
            (&single_input, &single_result)
        };
        for (controls, fault, status) in [(0x3f80u32, 0u64, 0x21), (0x0f00, 19, 1)] {
            let (vm, _memory, mut cpu) = seeded(&code, 0x181, false);
            let mut expected = {
                let mut sdk = SDK.lock().unwrap();
                let native = sdk.cpus.values_mut().next().unwrap();
                let cr4 = 0x20 | (1 << 9) | (1 << 10) | (1 << 18);
                native.registers.insert(40, cr4);
                native.vmcs.insert(0x6804, cr4);
                native.registers.insert(50, 7);
                native.fpstate[512] |= 7;
                native.fpstate[24..28].copy_from_slice(&controls.to_le_bytes());
                native.fpstate[160..176].fill(0xa5);
                native.fpstate[576..592].fill(0x5a);
                native.fpstate.clone()
            };
            let check_exit = |exit| {
                assert!(
                    matches!(exit,
                        VcpuExit::MmioRead { addr: 0xfee0_0000, size } if size == width
                    ),
                    "{exit:?}"
                )
            };
            check_exit(cpu.run().unwrap());
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
            assert_eq!(saved.state.pc(), 0x100);
            drop(boundary);
            drop(cpu);
            drop(vm);

            let (_vm, _memory, mut cpu) = seeded(&[0xf4], 0x181, false);
            cpu.restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
                .unwrap();
            let before = entries();
            check_exit(cpu.run().unwrap());
            assert_eq!(entries(), before);
            cpu.complete_io_in(&input[..usize::from(width)]);
            cpu.io_completion_result().unwrap();

            expected[24..28].copy_from_slice(&(controls | status).to_le_bytes());
            if fault == 0 {
                let used = if double { usize::from(width) / 2 } else { 16 };
                expected[160..176].fill(0);
                expected[160..160 + used].copy_from_slice(&result[..used]);
                match form {
                    1 => expected[576..592].fill(0),
                    2 => expected[576..592].copy_from_slice(&result[16..]),
                    _ => (),
                }
            }
            let sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values().next().unwrap();
            assert_eq!(native.fpstate, expected);
            if fault == 0 {
                assert_eq!(native.registers[&0], 0x104);
            } else {
                assert_eq!(native.registers[&0], 0x100);
                assert_eq!(native.vmcs[&0x4016], (1 << 31) | 0x300 | fault);
                assert_eq!(native.vmcs.get(&0x6822).copied().unwrap_or(0), 0);
            }
        }
    }
}

#[test]
fn f16c_fault_does_not_publish_device_output_or_retire() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (osxmmexcpt, event) in [(false, 6), (true, 19)] {
        for store in [false, true] {
            let code: &[u8] = if store {
                &[0xc4, 0xe3, 0x79, 0x1d, 0x03, 0]
            } else {
                &[0xc4, 0xe2, 0x79, 0x13, 0x03]
            };
            let (vm, _memory, mut cpu) = seeded(code, if store { 0x182 } else { 0x181 }, false);
            let mut expected = {
                let mut sdk = SDK.lock().unwrap();
                let native = sdk.cpus.values_mut().next().unwrap();
                let cr4 = 0x20 | (u64::from(osxmmexcpt) << 10) | (1 << 18);
                native.registers.insert(40, cr4);
                native.vmcs.insert(0x6804, cr4);
                native.registers.insert(50, 7);
                native.fpstate[512] |= 7;
                native.fpstate[24..28].copy_from_slice(&0x1f00u32.to_le_bytes());
                native.fpstate[160..164].copy_from_slice(&0x7f80_0001u32.to_le_bytes());
                if store {
                    // Let run return on a subsequent host exit after queuing the fault.
                    native.vmcs.insert(0x4404, 0x8000_030d);
                    native.exits.push_back(0);
                }
                native.fpstate.clone()
            };
            if store {
                let before = entries();
                assert!(matches!(cpu.run().unwrap(), VcpuExit::Exception(13)));
                assert_eq!(entries(), before + 2);
            } else {
                assert!(matches!(
                    cpu.run().unwrap(),
                    VcpuExit::MmioRead { size: 8, .. }
                ));
                cpu.complete_io_in(&[1, 0x7c, 0, 0, 0, 0, 0, 0]);
                cpu.io_completion_result().unwrap();
            }
            expected[24..28].copy_from_slice(&0x1f01u32.to_le_bytes());
            let sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values().next().unwrap();
            assert_eq!(native.fpstate, expected);
            assert_eq!(native.registers[&0], 0x100);
            let valid = if store { 0 } else { 1 << 31 };
            assert_eq!(native.vmcs[&0x4016], valid | 0x300 | event);
            assert_eq!(native.vmcs.get(&0x6822).copied().unwrap_or(0), 0);
            drop(sdk);
            if !store {
                let boundary = vm.checkpoint_boundary().unwrap();
                let (saved, _) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
                assert_eq!(saved.state.pc(), 0x100);
            }
        }
    }
}

#[test]
fn scalar_xmm_mmio_resumes_without_reentering_and_preserves_the_other_simd_lanes() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (code, size, reading, zero_upper) in [
        (&[0x66, 0x44, 0x0f, 0x6e, 0x3b][..], 4, true, false),
        (&[0x66, 0x4c, 0x0f, 0x7e, 0x3b][..], 8, false, false),
        (&[0xc5, 0x79, 0x6e, 0x3b][..], 4, true, true),
        (&[0xc4, 0x61, 0xf9, 0x7e, 0x3b][..], 8, false, false),
    ] {
        let qualification = if reading { 0x181 } else { 0x182 };
        let (vm, memory, mut source) = seeded(code, qualification, false);
        let mut fp = {
            let mut sdk = SDK.lock().unwrap();
            let cpu = sdk.cpus.values_mut().next().unwrap();
            cpu.fpstate[512] |= 6; // Legacy SSE and YMM use.
            cpu.fpstate[160..416].fill(0xa5);
            cpu.fpstate[400..408].copy_from_slice(&0x8877_6655_4433_2211u64.to_le_bytes());
            cpu.fpstate[576..832].fill(0x5a);
            cpu.fpstate.clone()
        };
        let exit = source.run().unwrap();
        match exit {
            VcpuExit::MmioRead {
                size: expected,
                addr,
            } if reading => {
                assert_eq!(expected, size);
                assert_eq!(addr, 0xfee0_0000);
            }
            VcpuExit::MmioWrite { ref data, addr } if !reading => {
                assert_eq!(data.as_slice(), &fp[400..408]);
                assert_eq!(addr, 0xfee0_0000);
            }
            _ => panic!("unexpected exit {exit:?}"),
        }
        let boundary = vm.checkpoint_boundary().unwrap();
        let (public, private) = source.capture_checkpoint_record(&boundary, None).unwrap();
        drop(boundary);
        drop(source);
        drop(vm);
        drop(memory);

        let (vm, memory, mut target) = seeded(code, qualification, false);
        target
            .restore_checkpoint_context(&public.state, &public.emulator, private.as_ref())
            .unwrap();
        let before = entries();
        assert_eq!(format!("{:?}", target.run().unwrap()), format!("{exit:?}"));
        assert_eq!(entries(), before);
        if reading {
            target.complete_io_in(&[0x21, 0x43, 0x65, 0x87]);
            fp[400..404].copy_from_slice(&[0x21, 0x43, 0x65, 0x87]);
            fp[404..416].fill(0);
            if zero_upper {
                fp[816..832].fill(0);
            }
        } else {
            target.complete_io_out().unwrap();
        }
        target.io_completion_result().unwrap();
        assert_eq!(entries(), before);
        let CpuState::X86_64(state) = target.get_state().unwrap() else {
            panic!("wrong architecture")
        };
        assert_eq!(state.regs.rip, 0x100 + code.len() as u64);
        assert_eq!(state.regs.rax, 2);
        assert_eq!(state.regs.rflags & 0x1_0300, 0x300);
        let sdk = SDK.lock().unwrap();
        let cpu = sdk.cpus.values().next().unwrap();
        assert_eq!(cpu.fpstate, fp);
        drop(sdk);
        drop(target);
        drop(vm);
        drop(memory);
    }
}

#[test]
fn ymm_mmio_watches_the_full_linear_operand_and_requires_guest_avx() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let address = 0xfee0_0000;
    for (avx, offset, expected) in [
        (false, 31, None),
        (true, 31, Some(0x1001)),
        (true, 32, Some(0)),
    ] {
        let (_vm, _memory, mut cpu) = seeded(&[0xc5, 0x7e, 0x6f, 0x3b], 0x181, false);
        {
            let mut sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values_mut().next().unwrap();
            native.registers.insert(1, 0x1_0202);
            native.registers.insert(41, address + offset);
            native.vmcs.insert(0x681a, 0x3_0401); // Match a single read/write byte.
            let cr4 = 0x20 | (1 << 18);
            native.registers.insert(40, cr4);
            native.vmcs.insert(0x6804, cr4);
            native.registers.insert(50, if avx { 7 } else { 3 });
        }
        let result = cpu.run();
        let Some(expected) = expected else {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("requires enabled guest AVX")
            );
            continue;
        };
        assert!(
            matches!(result.unwrap(), VcpuExit::MmioRead { addr, size: 32 }
                         if addr == address)
        );
        cpu.complete_io_in(&[0xa5; 32]);
        cpu.io_completion_result().unwrap();
        assert_eq!(
            SDK.lock()
                .unwrap()
                .cpus
                .values()
                .next()
                .unwrap()
                .vmcs
                .get(&0x6822)
                .copied()
                .unwrap_or(0),
            expected,
        );
    }
}

#[test]
fn xmm_element_requests_preserve_merge_and_store_bytes_through_owner_restore() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    const ADDRESS: u64 = 0xfee0_0000;
    let cases: [(&[u8], u8, bool, bool); 4] = [
        (&[0x66, 0x44, 0x0f, 0x3a, 0x20, 0x3b, 0xff], 1, true, false), // PINSRB.
        (&[0xc4, 0x63, 0x11, 0x21, 0x3b, 0xe3], 4, true, true),        // VINSERTPS.
        (&[0x66, 0x44, 0x0f, 0x3a, 0x15, 0x3b, 0xff], 2, false, false), // PEXTRW.
        (&[0xc4, 0x63, 0xf9, 0x16, 0x3b, 0xff], 8, false, true),       // VPEXTRQ.
    ];
    for (code, width, reading, vex) in cases {
        for watch_after in [false, true] {
            let qualification = if reading { 0x181 } else { 0x182 };
            let (vm, memory, mut source) = seeded(code, qualification, false);
            let width_usize = usize::from(width);
            let original: [u8; 16] = std::array::from_fn(|index| 0x20 + index as u8);
            let merger: [u8; 16] = std::array::from_fn(|index| 0x60 + index as u8);
            let reply = [0x31, 0xca, 0x68, 0x5e];
            let mut fp = {
                let mut sdk = SDK.lock().unwrap();
                let native = sdk.cpus.values_mut().next().unwrap();
                native.registers.insert(1, 0x202);
                let cr4 = 0x20 | (1 << 18);
                native.registers.insert(40, cr4);
                native.vmcs.insert(0x6804, cr4);
                native.registers.insert(50, 7);
                native
                    .registers
                    .insert(41, ADDRESS + u64::from(width) - u64::from(!watch_after));
                native.vmcs.insert(0x681a, 0x3_0401);
                native.fpstate[512] |= 6;
                native.fpstate[368..384].copy_from_slice(&merger); // XMM13.
                native.fpstate[400..416].copy_from_slice(&original); // XMM15.
                native.fpstate[816..832].fill(0x75);
                native.fpstate.clone()
            };
            let check_pending = |cpu: &mut dyn VCpu| {
                match cpu.run().unwrap() {
                    VcpuExit::MmioRead { addr, size } if reading => {
                        assert_eq!((addr, size), (ADDRESS, width))
                    }
                    VcpuExit::MmioWrite { addr, data } if !reading => {
                        assert_eq!(addr, ADDRESS);
                        assert_eq!(data, original[16 - width_usize..]);
                    }
                    exit => panic!("unexpected XMM element exit {exit:?}"),
                }
                assert!(cpu.io_completion_result().is_err());
            };
            check_pending(source.as_mut());
            let boundary = vm.checkpoint_boundary().unwrap();
            let (saved, private) = source.capture_checkpoint_record(&boundary, None).unwrap();
            drop(boundary);
            drop(source);
            drop(vm);
            drop(memory);
            let (_vm, _memory, mut target) = seeded(&[0x0f, 0x0b], qualification, false);
            target
                .restore_checkpoint_context(&saved.state, &saved.emulator, private.as_ref())
                .unwrap();
            let before = entries();
            check_pending(target.as_mut());
            if reading {
                target.complete_io_in(&reply[..width_usize]);
                if vex {
                    fp[400..416].copy_from_slice(&merger);
                    fp[400..408].fill(0);
                    fp[408..412].copy_from_slice(&reply);
                    fp[816..832].fill(0);
                } else {
                    fp[415] = reply[0];
                }
            } else {
                target.complete_io_out().unwrap();
            }
            target.io_completion_result().unwrap();
            assert_eq!(entries(), before);
            assert_eq!(target.get_state().unwrap().pc(), 0x100 + code.len() as u64);
            let sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values().next().unwrap();
            assert_eq!(native.fpstate, fp);
            assert_eq!(
                native.vmcs.get(&0x6822).copied().unwrap_or(0),
                if watch_after { 0 } else { 0x1001 }
            );
        }
    }
}

#[test]
fn narrow_vector_watch_uses_the_device_width_through_owner_restore() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    const ADDRESS: u64 = 0xfee0_0000;
    // PMOVSXBQ xmm15,[rbx] inserts two sign-extended bytes into a 16 B XMM.
    let code = [0x66, 0x44, 0x0f, 0x38, 0x22, 0x3b];
    for (offset, causes) in [(1, 0x1001), (2, 0)] {
        let (vm, memory, mut source) = seeded(&code, 0x181, false);
        {
            let mut sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values_mut().next().unwrap();
            native.registers.insert(1, 0x202); // TF clear.
            native.registers.insert(41, ADDRESS + offset);
            native.vmcs.insert(0x681a, 0x3_0401); // One-byte read/write watch.
        }
        assert!(matches!(
            source.run().unwrap(),
            VcpuExit::MmioRead {
                addr: ADDRESS,
                size: 2
            }
        ));
        assert!(source.io_completion_result().is_err());
        let boundary = vm.checkpoint_boundary().unwrap();
        let (public, private) = source.capture_checkpoint_record(&boundary, None).unwrap();
        drop(boundary);
        drop(source);
        drop(vm);
        drop(memory);

        // The destination's fetched bytes are UD2. Only the retained device
        // request can complete the saved instruction.
        let (vm, memory, mut restored) = seeded(&[0x0f, 0x0b], 0x181, false);
        restored
            .restore_checkpoint_context(&public.state, &public.emulator, private.as_ref())
            .unwrap();
        let before_entries = entries();
        assert!(matches!(
            restored.run().unwrap(),
            VcpuExit::MmioRead {
                addr: ADDRESS,
                size: 2
            }
        ));
        restored.complete_io_in(&[0x81, 0x7e]);
        restored.io_completion_result().unwrap();
        assert_eq!(entries(), before_entries);
        let CpuState::X86_64(state) = restored.get_state().unwrap() else {
            unreachable!()
        };
        assert_eq!(state.regs.rip, 0x100 + code.len() as u64);
        assert_eq!(state.regs.xmm[15], [0xffff_ffff_ffff_ff81, 0x7e]);
        assert_eq!(
            SDK.lock()
                .unwrap()
                .cpus
                .values()
                .next()
                .unwrap()
                .vmcs
                .get(&0x6822)
                .copied()
                .unwrap_or(0),
            causes,
            "watch byte {offset}",
        );
        drop(restored);
        drop(vm);
        drop(memory);
    }
}

#[test]
fn scalar_mmio_data_breakpoint_is_pending_after_device_completion() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (vm, memory, mut cpu) = seeded(&[0x48, 0x8b, 0x03], 0x181, false);
    {
        let mut sdk = SDK.lock().unwrap();
        let native = sdk.cpus.values_mut().next().unwrap();
        native.registers.insert(1, 0x1_0202); // RF/IF set, TF clear.
        native.registers.insert(41, 0xfee0_0000); // DR0: exact linear byte.
        native.vmcs.insert(0x681a, 0x3_0401); // L0, read/write, one-byte length.
    }
    let exit = cpu.run().unwrap();
    assert!(matches!(exit, VcpuExit::MmioRead { size: 8, .. }));
    assert!(cpu.get_state().is_err());
    assert!(!cpu.inject_interrupt(0x51).unwrap());
    complete(cpu.as_mut(), &exit);
    let pending = SDK
        .lock()
        .unwrap()
        .cpus
        .values()
        .next()
        .unwrap()
        .vmcs
        .get(&0x6822)
        .copied()
        .unwrap_or(0);
    // SDM 19.3.1.2: a successful data access traps even with RF=1 and TF=0.
    // VM entry uses B0 plus enabled-breakpoint bit12 to deliver that trap.
    assert_eq!(
        pending, 0x1001,
        "data match was lost at emulated retirement"
    );
    assert!(!cpu.can_inject_interrupt());
    assert!(!cpu.inject_interrupt(0x51).unwrap());
    assert!(!cpu.inject_nmi().unwrap());
    drop(cpu);
    drop(vm);
    drop(memory);
}

#[test]
fn guest_tf_mmio_continues_after_source_owner_destruction_and_preserves_host_step() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (code, qualification, expected_rax) in [
        (&[0x48, 0x8b, 0x03][..], 0x181, 5),
        (&[0x48, 0x89, 0x03][..], 0x182, 2),
        (&[0x48, 0x03, 0x03][..], 0x181, 7),
        (&[0x48, 0x01, 0x03][..], 0x183, 2),
        (&[0x48, 0xc1, 0x23, 1][..], 0x182, 2),
        (&[0x48, 0x0f, 0xa4, 0x03, 1][..], 0x183, 2),
    ] {
        for btf in [false, true] {
            for enabled in [false, true]
                .into_iter()
                .filter(|e| cfg!(feature = "debug") || !e)
            {
                let (vm, memory, mut source) = seeded(code, qualification, btf);
                host_step(source.as_mut(), enabled);
                let exit = source.run().unwrap();
                assert!(matches!(
                    exit,
                    VcpuExit::MmioRead { .. }
                        | VcpuExit::MmioWrite { .. }
                        | VcpuExit::MmioRmw { .. }
                ));
                let boundary = vm.checkpoint_boundary().unwrap();
                let (public, private) = source.capture_checkpoint_record(&boundary, None).unwrap();
                let private = private.expect("native private record");
                let bytes = rax::codec::serialize(&(
                    public.state,
                    public.emulator,
                    private.kind,
                    private.data,
                ))
                .unwrap();
                drop(boundary);
                drop(source);
                drop(vm);
                drop(memory);
                let (vm, memory, mut destination) = seeded(code, qualification, btf);
                // This destination retains its current debugger configuration.
                host_step(destination.as_mut(), enabled);
                let (state, emulator, kind, data): (
                    CpuState,
                    rax::vm::snapshot::EmulatorState,
                    u32,
                    Vec<u8>,
                ) = rax::codec::deserialize_strict(&bytes).unwrap();
                let private = rax::vm::snapshot::BackendContext { kind, data };
                destination
                    .restore_checkpoint_context(&state, &emulator, Some(&private))
                    .unwrap();
                let before = entries();
                assert_eq!(
                    format!("{:?}", destination.run().unwrap()),
                    format!("{exit:?}")
                );
                assert_eq!(entries(), before, "restored input must not enter the SDK");
                complete(destination.as_mut(), &exit);
                let CpuState::X86_64(state) = destination.get_state().unwrap() else {
                    panic!("wrong architecture")
                };
                assert_eq!(state.regs.rax, expected_rax);
                assert_eq!(state.regs.rip, 0x100 + code.len() as u64);
                assert_eq!(state.regs.rflags & 0x1_0300, 0x300);
                let pending = SDK
                    .lock()
                    .unwrap()
                    .cpus
                    .values()
                    .next()
                    .unwrap()
                    .vmcs
                    .get(&0x6822)
                    .copied()
                    .unwrap_or(0);
                assert_eq!(pending, if btf { 0 } else { 1 << 14 });
                if !btf {
                    assert!(!destination.can_inject_interrupt());
                    assert!(!destination.inject_interrupt(0x51).unwrap());
                    assert!(!destination.inject_nmi().unwrap());
                }
                #[cfg(feature = "debug")]
                if enabled {
                    assert!(matches!(destination.run().unwrap(), VcpuExit::GdbStep));
                    assert_eq!(
                        entries(),
                        before,
                        "MTF completion must precede another entry"
                    );
                }
                assert_eq!(
                    SDK.lock()
                        .unwrap()
                        .cpus
                        .values()
                        .next()
                        .unwrap()
                        .vmcs
                        .get(&0x6822)
                        .copied()
                        .unwrap_or(0),
                    pending
                );
                drop(destination);
                drop(vm);
                drop(memory);
            }
        }
    }
}

#[test]
fn saved_pending_debug_traps_defer_irq_and_nmi_until_guest_delivery() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for pending in [1 << 12, 1 << 14, 0x500f] {
        let (vm, memory, mut cpu) = seeded(&[0x48, 0x8b, 0x03], 0x181, false);
        {
            let mut sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values_mut().next().unwrap();
            native.exits.clear();
            native.vmcs.insert(0x6822, pending);
        }
        let boundary = vm.checkpoint_boundary().unwrap();
        let (public, private) = cpu.capture_checkpoint_record(&boundary, None).unwrap();
        drop(boundary);
        cpu.restore_checkpoint_context(&public.state, &public.emulator, private.as_ref())
            .unwrap();
        for _ in 0..3 {
            assert!(!cpu.can_inject_interrupt());
            assert!(!cpu.inject_interrupt(0x51).unwrap());
            assert!(!cpu.inject_nmi().unwrap());
        }
        {
            let mut sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values_mut().next().unwrap();
            assert_eq!(native.vmcs.get(&0x6822).copied().unwrap_or(0), pending);
            assert_eq!(
                native.vmcs.get(&0x4016).copied().unwrap_or(0) & (1 << 31),
                0
            );
            // The SDK fixture has no guest. Model completed guest #DB delivery.
            native.vmcs.insert(0x6822, 0);
        }
        assert!(cpu.can_inject_interrupt());
        assert!(cpu.inject_interrupt(0x51).unwrap());
        assert!(!cpu.inject_nmi().unwrap());
        drop(cpu);
        drop(vm);
        drop(memory);
    }
}

#[test]
fn scalar_data_causes_survive_fresh_pending_and_retired_owner_replacement() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    type Owner = (Box<dyn rax::backend::Vm>, GuestMemoryWrapper, Box<dyn VCpu>);
    for (code, qualification, writing) in [
        (&[0x48, 0x8b, 0x03][..], 0x181, false),
        (&[0x48, 0x89, 0x03][..], 0x182, true),
        (&[0x48, 0x03, 0x03][..], 0x181, false),
        (&[0x48, 0x3b, 0x03][..], 0x181, false),
        (&[0x48, 0x01, 0x03][..], 0x183, true),
        (&[0x48, 0xc1, 0x23, 0][..], 0x182, true),
        (&[0x48, 0xc1, 0x23, 1][..], 0x182, true),
        (&[0x48, 0x0f, 0xa4, 0x03, 1][..], 0x183, true),
    ] {
        for tf in [false, true] {
            for enabled in [false, true]
                .into_iter()
                .filter(|e| cfg!(feature = "debug") || !e)
            {
                for phase in 0..3 {
                    let (mut vm, mut memory, mut cpu) = seeded(code, qualification, false);
                    host_step(cpu.as_mut(), enabled);
                    {
                        let mut sdk = SDK.lock().unwrap();
                        let native = sdk.cpus.values_mut().next().unwrap();
                        native
                            .registers
                            .insert(1, 0x1_0202 | if tf { 0x100 } else { 0 });
                        native.registers.insert(47, 0xffff_0ff0);
                        for (register, address) in [
                            (41, 0xfee0_0000),
                            (42, 0xfee0_0001),
                            (43, 0xfee0_0007),
                            (44, 0xfee0_0008),
                        ] {
                            native.registers.insert(register, address);
                        }
                        native.vmcs.insert(
                            0x681a,
                            0x479 | (3 << 16) | (1 << 20) | (3 << 24) | (3 << 28),
                        );
                    }
                    let transfer = |(vm, memory, cpu): Owner| -> Owner {
                        let boundary = vm.checkpoint_boundary().unwrap();
                        let (public, private) =
                            cpu.capture_checkpoint_record(&boundary, None).unwrap();
                        let private = private.unwrap();
                        let bytes = rax::codec::serialize(&(
                            public.state,
                            public.emulator,
                            private.kind,
                            private.data,
                        ))
                        .unwrap();
                        drop(boundary);
                        drop(cpu);
                        drop(vm);
                        drop(memory);
                        let (vm, memory, mut cpu) = seeded(code, qualification, false);
                        host_step(cpu.as_mut(), enabled);
                        let (state, emulator, kind, data): (
                            CpuState,
                            rax::vm::snapshot::EmulatorState,
                            u32,
                            Vec<u8>,
                        ) = rax::codec::deserialize_strict(&bytes).unwrap();
                        cpu.restore_checkpoint_context(
                            &state,
                            &emulator,
                            Some(&rax::vm::snapshot::BackendContext { kind, data }),
                        )
                        .unwrap();
                        (vm, memory, cpu)
                    };
                    let exit = cpu.run().unwrap();
                    assert!(cpu.get_state().is_err());
                    assert!(!cpu.inject_nmi().unwrap());
                    let entry_count = entries();
                    assert_eq!(format!("{:?}", cpu.run().unwrap()), format!("{exit:?}"));
                    assert_eq!(entries(), entry_count);
                    if phase == 1 {
                        (vm, memory, cpu) = transfer((vm, memory, cpu));
                        assert_eq!(format!("{:?}", cpu.run().unwrap()), format!("{exit:?}"));
                    }
                    complete(cpu.as_mut(), &exit);
                    if phase == 2 {
                        (vm, memory, cpu) = transfer((vm, memory, cpu));
                    }
                    let expected =
                        0x1000 | if writing { 7 } else { 5 } | if tf { 0x4000 } else { 0 };
                    {
                        let sdk = SDK.lock().unwrap();
                        let native = sdk.cpus.values().next().unwrap();
                        assert_eq!(native.vmcs.get(&0x6822).copied().unwrap_or(0), expected);
                        assert_eq!(
                            native.registers[&47], 0xffff_0ff0,
                            "emulation must not publish DR6 before actual #DB delivery"
                        );
                    }
                    let CpuState::X86_64(state) = cpu.get_state().unwrap() else {
                        unreachable!()
                    };
                    assert_eq!(state.regs.rip, 0x100 + code.len() as u64);
                    assert_eq!(
                        state.regs.rflags & 0x1_0300,
                        0x200 | if tf { 0x100 } else { 0 }
                    );
                    assert!(!cpu.can_inject_interrupt());
                    assert!(!cpu.inject_interrupt(0x51).unwrap());
                    assert!(!cpu.inject_nmi().unwrap());
                    #[cfg(feature = "debug")]
                    if enabled {
                        let entry_count = entries();
                        assert!(matches!(cpu.run().unwrap(), VcpuExit::GdbStep));
                        assert_eq!(entries(), entry_count);
                    }
                    drop(cpu);
                    drop(vm);
                    drop(memory);
                }
            }
        }
    }
}

#[test]
fn data_breakpoints_compare_linear_aliases_and_ignore_unwatched_address_reads() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for watched_alias in [false, true] {
        let (vm, memory, mut cpu) = seeded(&[0x48, 0x8b, 0x03], 0x181, false);
        let alias = 0xcee0_0000u64;
        let pde = 0x3000 + ((alias >> 21) & 511) * 8;
        memory
            .memory()
            .write_slice(&0xfee0_0083u64.to_le_bytes(), GuestAddress(pde))
            .unwrap();
        {
            let mut sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values_mut().next().unwrap();
            native.registers.insert(1, 0x202);
            native.registers.insert(5, alias);
            native
                .registers
                .insert(41, if watched_alias { alias } else { 0xfee0_0000 });
            native.vmcs.insert(0x640a, alias);
            native.vmcs.insert(0x681a, 0x3_0401);
        }
        let exit = cpu.run().unwrap();
        complete(cpu.as_mut(), &exit);
        let pending = SDK
            .lock()
            .unwrap()
            .cpus
            .values()
            .next()
            .unwrap()
            .vmcs
            .get(&0x6822)
            .copied()
            .unwrap_or(0);
        assert_eq!(pending, if watched_alias { 0x1001 } else { 0 });
        assert_eq!(cpu.can_inject_interrupt(), !watched_alias);
        drop(cpu);
        drop(vm);
        drop(memory);
    }
    let (vm, memory, mut cpu) = seeded(&[0x48, 0x8b, 0x03], 0x181, false);
    {
        let mut sdk = SDK.lock().unwrap();
        let native = sdk.cpus.values_mut().next().unwrap();
        native.registers.insert(1, 0x202);
        native.vmcs.insert(0x681a, 0x400);
        native.data_debug_fault = Some(DataDebugFault::AddressRead(41));
    }
    let exit = cpu.run().unwrap();
    complete(cpu.as_mut(), &exit);
    assert_eq!(
        SDK.lock()
            .unwrap()
            .cpus
            .values()
            .next()
            .unwrap()
            .vmcs
            .get(&0x6822)
            .copied()
            .unwrap_or(0),
        0
    );
    drop(cpu);
    drop(vm);
    drop(memory);
}

#[test]
fn data_debug_sdk_failures_fence_entry_without_exporting_a_device_access() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for fault in [
        DataDebugFault::ControlRead,
        DataDebugFault::AddressRead(41),
        DataDebugFault::AddressRead(42),
        DataDebugFault::PendingRead,
        DataDebugFault::PendingWriteBefore,
        DataDebugFault::PendingWriteAfter,
    ] {
        let (vm, memory, mut cpu) = seeded(&[0x48, 0x8b, 0x03], 0x181, false);
        {
            let mut sdk = SDK.lock().unwrap();
            let native = sdk.cpus.values_mut().next().unwrap();
            native.registers.insert(1, 0x202);
            native.registers.insert(41, 0xfee0_0000);
            native.registers.insert(42, 0xfee0_0001);
            native
                .vmcs
                .insert(0x681a, 0x400 | 5 | (3 << 16) | (3 << 20));
            native.data_debug_fault = Some(fault);
        }
        assert!(cpu.run().is_err(), "{fault:?}");
        let before = entries();
        for _ in 0..3 {
            assert!(cpu.run().is_err());
            assert!(cpu.get_state().is_err());
            assert!(!cpu.can_inject_interrupt());
            assert!(!cpu.inject_nmi().unwrap());
            assert_eq!(entries(), before);
        }
        let boundary = vm.checkpoint_boundary().unwrap();
        let captured = cpu.capture_checkpoint_record(&boundary, None);
        drop(boundary);
        let terminal = match fault {
            DataDebugFault::PendingWriteBefore | DataDebugFault::PendingWriteAfter => {
                let (public, private) = captured.unwrap();
                let private = private.unwrap();
                Some(
                    rax::codec::serialize(&(
                        public.state,
                        public.emulator,
                        private.kind,
                        private.data,
                    ))
                    .unwrap(),
                )
            }
            _ => {
                assert!(
                    captured.is_err(),
                    "a retained SDK read failure prevents capture"
                );
                None
            }
        };
        drop(cpu);
        drop(vm);
        drop(memory);
        if let Some(bytes) = terminal {
            let (state, emulator, kind, data): (
                CpuState,
                rax::vm::snapshot::EmulatorState,
                u32,
                Vec<u8>,
            ) = rax::codec::deserialize_strict(&bytes).unwrap();
            let (vm, memory, mut cpu) = seeded(&[0x48, 0x8b, 0x03], 0x181, false);
            cpu.restore_checkpoint_context(
                &state,
                &emulator,
                Some(&rax::vm::snapshot::BackendContext { kind, data }),
            )
            .unwrap();
            let before = entries();
            assert!(
                cpu.run().is_err(),
                "restoring readable terminal state must retain its fence"
            );
            assert!(cpu.get_state().is_err());
            assert!(!cpu.can_inject_interrupt());
            assert!(!cpu.inject_nmi().unwrap());
            assert_eq!(entries(), before);
            drop(cpu);
            drop(vm);
            drop(memory);
        }
    }
}

#[test]
fn cmpxchg16b_last_byte_watch_survives_detached_mmio_completion() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let code = [0xf0, 0x48, 0x0f, 0xc7, 0x0b];
    let (vm, memory, mut source) = seeded(&code, 0x183, false);
    {
        let mut sdk = SDK.lock().unwrap();
        let native = sdk.cpus.values_mut().next().unwrap();
        native.registers.insert(1, 0x1_0202); // RF/IF set, TF clear.
        native.registers.insert(41, 0xfee0_000f); // DR0, last byte.
        native.registers.insert(42, 0xfee0_0010); // DR1, first byte outside.
        native.vmcs.insert(0x681a, 0x33_0405); // Two one-byte read/write watches.
    }
    let exit = source.run().unwrap();
    assert!(matches!(
        exit,
        VcpuExit::MmioRmw {
            addr: 0xfee0_0000,
            size: 16,
            ..
        }
    ));
    assert!(!source.inject_interrupt(0x51).unwrap());
    let boundary = vm.checkpoint_boundary().unwrap();
    let (public, native) = source.capture_checkpoint_record(&boundary, None).unwrap();
    let native = native.expect("pending native MMIO context");
    drop(boundary);
    drop(source);
    drop(vm);
    drop(memory);

    let (_vm, _memory, mut target) = seeded(&code, 0x183, false);
    target
        .restore_checkpoint_context(&public.state, &public.emulator, Some(&native))
        .unwrap();
    let before = entries();
    assert_eq!(format!("{:?}", target.run().unwrap()), format!("{exit:?}"));
    target.complete_io_in(&2u128.to_le_bytes());
    target.io_completion_result().unwrap();
    assert_eq!(entries(), before);
    assert_eq!(target.get_state().unwrap().pc(), 0x100 + code.len() as u64);

    let pending = SDK
        .lock()
        .unwrap()
        .cpus
        .values()
        .next()
        .unwrap()
        .vmcs
        .get(&0x6822)
        .copied();
    assert_eq!(pending, Some(0x1001));
    assert!(!target.inject_interrupt(0x51).unwrap());
    assert!(!target.inject_nmi().unwrap());
}
