//! Replay independent native query results through the actual service transport.
use super::file_open_tests::Harness;
use crate::user::windows::arch::WinArch;
use crate::user::windows::memory::{Mem, prot};
use crate::user::windows::objects::{CURRENT_PROCESS, CURRENT_THREAD, Object};
use crate::user::windows::process::Proc;

fn rows(arch: WinArch) -> &'static str {
    match arch {
        WinArch::Arm64 => include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/specifications/windows/native-object-handle-flags/arm64-native-v1.txt"
        )),
        WinArch::X64 => include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/specifications/windows/native-object-handle-flags/x64-native-v1.txt"
        )),
        WinArch::X86 => include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/docs/specifications/windows/native-object-handle-flags/x86-native-v1.txt"
        )),
    }
}

fn location(p: &mut Proc, base: u64, mode: u64, delta: u64) -> u64 {
    if mode == 1 {
        return 0;
    }
    if mode == 2 {
        return 1;
    }
    let protections = [
        prot::READONLY,
        prot::NOACCESS,
        prot::READWRITE | prot::GUARD,
        prot::READONLY | prot::GUARD,
    ];
    match mode {
        3..=6 => {
            p.vm.protect(base, 4096, protections[(mode - 3) as usize])
                .unwrap();
        }
        8..=11 => {
            p.vm.protect(base + 4096, 4096, protections[(mode - 8) as usize])
                .unwrap();
        }
        0 | 7 => {}
        _ => panic!("unknown native location mode {mode}"),
    }
    base + 4096 - if mode >= 7 { 1 } else { 16 } + delta
}

fn decode_bytes(s: &str) -> Vec<u8> {
    assert_eq!(s.len(), 128);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn native_object_handle_flags_replay_all_852_status_copy_guard_and_alias_cases() {
    let mut total = 0;
    for arch in WinArch::ALL {
        let mut h = Harness::new(arch);
        let p = h.process.state_mut();
        let event = p.objects.create(Object::Event {
            manual: false,
            signaled: 0,
        });
        let real = u64::from(p.objects.open(event, false));
        let zero_access = u64::from(p.objects.open_access(event, false, 0).unwrap());
        let process = p
            .objects
            .iter()
            .find_map(|(id, object)| {
                matches!(object, Object::Process { pid, .. } if *pid == p.pid).then_some(id)
            })
            .unwrap();
        let thread = p
            .objects
            .iter()
            .find_map(|(id, object)| matches!(object, Object::Thread { .. }).then_some(id))
            .unwrap();
        let process_handle = u64::from(p.objects.open(process, false));
        let thread_handle = u64::from(p.objects.open(thread, false));
        let closed = u64::from(p.objects.open(event, false));
        p.objects.close(closed).unwrap();
        let handles = [
            real,
            zero_access,
            process_handle,
            thread_handle,
            closed,
            0,
            0x1234_5678,
            arch.ptr(CURRENT_PROCESS),
            arch.ptr(CURRENT_THREAD),
            arch.ptr(u64::MAX - 2),
            arch.ptr(u64::MAX - 3),
            arch.ptr(u64::MAX - 4),
            arch.ptr(u64::MAX - 5),
            real | 1,
            real | 2,
            real | 3,
        ];
        let count = p.objects.handle_count();
        let out_base = h.base;
        let ret_base = out_base + 3 * 4096;
        let mut cases = 0;
        for line in rows(arch).lines().filter(|line| line.starts_with("case ")) {
            let words: Vec<_> = line.split_whitespace().collect();
            assert_eq!(words.len(), 18);
            let row: Vec<_> = words[1..16]
                .iter()
                .map(|s| u64::from_str_radix(s, 16).unwrap())
                .collect();
            let [
                index,
                kind,
                flags,
                class,
                length,
                out_mode,
                ret_mode,
                out_delta,
                ret_delta,
                status,
                exception,
                op0,
                op1,
                rp0,
                rp1,
            ] = row[..]
            else {
                unreachable!()
            };
            assert_eq!(index, cases);
            assert_eq!(exception, 0, "native query must return an NTSTATUS");
            let p = h.process.state_mut();
            for (base, byte) in [(out_base, 0xcc), (ret_base, 0xdd)] {
                p.vm.protect(base, 12288, prot::READWRITE).unwrap();
                p.space.wr(base, &vec![byte; 12288]).unwrap();
            }
            assert!(p.objects.set_flags(real, 3, flags as u32));
            let out = location(p, out_base, out_mode, out_delta);
            let ret = if ret_mode >= 20 {
                out.checked_add_signed([0, 1, -1, 4][(ret_mode - 20) as usize])
                    .unwrap()
            } else {
                location(p, ret_base, ret_mode, ret_delta)
            };
            let label = format!("{arch}/case{index}");
            assert_eq!(
                h.invoke_api(
                    "NtQueryObject",
                    &[handles[kind as usize], class, out, length, ret]
                ),
                status as u32,
                "{label}"
            );
            let p = h.process.state_mut();
            let protections = [out_base, out_base + 4096, ret_base, ret_base + 4096]
                .map(|base| u64::from(p.vm.query(base).unwrap().protect));
            assert_eq!(
                protections,
                [op0, op1, rp0, rp1],
                "{label}/guard visitation"
            );
            p.vm.protect(out_base, 12288, prot::READWRITE).unwrap();
            p.vm.protect(ret_base, 12288, prot::READWRITE).unwrap();
            assert_eq!(
                p.space.bytes(out_base + 4096 - 32, 64).unwrap(),
                decode_bytes(words[16]),
                "{label}/output"
            );
            assert_eq!(
                p.space.bytes(ret_base + 4096 - 32, 64).unwrap(),
                decode_bytes(words[17]),
                "{label}/ReturnLength"
            );
            assert_eq!(
                p.objects.flags(real),
                Some(flags as u32),
                "{label}/read-only handle state"
            );
            assert_eq!(
                p.objects.flags(zero_access),
                Some(0),
                "{label}/per-handle flags"
            );
            assert_eq!(p.objects.access(zero_access), Some(0));
            assert_eq!(p.objects.handle_count(), count);
            cases += 1;
        }
        assert_eq!(cases, 284);
        assert!(h.process.state_mut().objects.set_flags(real, 3, 0));
        total += cases;
    }
    assert_eq!(total, 852);
}

#[test]
fn object_handle_query_builtin_and_raw_service_share_one_abi_and_preserve_last_error() {
    use super::{Outcome, dispatch, fixture};
    use crate::user::windows::hle::{Arg, Conv, Item};
    use crate::user::windows::{dll, layout};
    for arch in WinArch::ALL {
        let exports: Vec<_> = dll::find("ntdll.dll")
            .unwrap()
            .exports
            .iter()
            .flat_map(|family| family.iter())
            .filter(|e| e.archs.has(arch))
            .collect();
        let selected: Vec<_> = exports
            .iter()
            .enumerate()
            .filter(|(_, e)| e.name == "NtQueryObject")
            .collect();
        assert_eq!(selected.len(), 1);
        let prior = exports
            .iter()
            .position(|e| e.name == "NtFlushProcessWriteBuffers")
            .unwrap();
        assert_eq!(
            selected[0].0,
            prior + 1,
            "append without shifting prior exports"
        );
        let Item::Func(api) = &selected[0].1.item else {
            panic!("function export")
        };
        let raw = dll::nt_service("NtQueryObject", arch).unwrap();
        assert_eq!(raw.name, api.name);
        assert_eq!(raw.conv, api.conv);
        assert_eq!(raw.args, api.args);
        assert_eq!(api.conv, Conv::Stdcall);
        assert_eq!(api.args, [Arg::Ptr, Arg::I32, Arg::Ptr, Arg::I32, Arg::Ptr]);
        let (mut process, mut t) = fixture(arch, "NtQueryObject", 0x10);
        let p = process.state_mut();
        let handle = u64::from(p.objects.insert(Object::Event {
            manual: false,
            signaled: 0,
        }));
        assert!(p.objects.set_flags(handle, 3, 3));
        let sp = t.cpu.sp();
        let last_error = t.teb + layout::offsets(arch).teb_last_error;
        p.space.w32(last_error, 0x5a17_0042).unwrap();
        let out = sp - 128;
        let returned = out + 16;
        p.space.wr(out, &[0xa5; 32]).unwrap();
        for (index, argument) in [handle, 4, out, 2, returned].into_iter().enumerate() {
            match arch {
                WinArch::X86 => p
                    .space
                    .w32(sp + 4 + index as u64 * 4, argument as u32)
                    .unwrap(),
                WinArch::X64 if index < 4 => t.cpu.set_gpr([1, 2, 8, 9][index], argument),
                WinArch::X64 => p.space.w64(sp + 0x28, argument).unwrap(),
                WinArch::Arm64 => t.cpu.set_gpr(index, argument),
            }
        }
        const RETURN: u64 = 0x1234_0004;
        if arch == WinArch::Arm64 {
            t.cpu.set_gpr(30, RETURN);
        } else {
            p.space.wptr(sp, arch.ptr_size(), RETURN).unwrap();
        }
        assert_eq!(
            dispatch::enter(p, &mut t, api, 0x1234_0000),
            Outcome::Continue
        );
        assert_eq!(t.cpu.gpr(0), 0);
        assert_eq!(t.cpu.pc(), RETURN);
        assert_eq!(
            t.cpu.sp(),
            sp + if arch == WinArch::Arm64 {
                0
            } else if arch == WinArch::X86 {
                24
            } else {
                8
            }
        );
        assert_eq!(p.space.u16(out).unwrap(), 0x0101);
        assert_eq!(p.space.u32(returned).unwrap(), 2);
        assert_eq!(p.space.u32(last_error).unwrap(), 0x5a17_0042);
        assert!(t.frames.is_empty());
    }
}

#[test]
fn object_basic_query_preserves_exact_size_probe_order_and_aliased_output() {
    use crate::user::windows::nt::status::*;

    for arch in WinArch::ALL {
        let mut h = Harness::new(arch);
        let out = h.base;
        let returned = out + 61;
        let (event, original, alias) = {
            let objects = &mut h.process.state_mut().objects;
            let event = objects.create(Object::Event {
                manual: false,
                signaled: 0,
            });
            let original = u64::from(objects.open_access(event, false, 0x001f0003).unwrap());
            let alias = u64::from(objects.open_access(event, true, 0).unwrap());
            assert!(objects.set_flags(alias, 2, 2));
            objects.retain(event);
            (event, original, alias)
        };
        let query = |h: &mut Harness, handle, address, length, length_at| {
            h.process.state_mut().space.wr(out, &[0xa5; 72]).unwrap();
            let status = h.invoke_api("NtQueryObject", &[handle, 0, address, length, length_at]);
            let data = h.process.state_mut().space.bytes(out, 72).unwrap();
            (status, data)
        };

        let wow = arch == WinArch::X86;
        let cases = [
            (original, out, 0, returned, STATUS_INFO_LENGTH_MISMATCH),
            (original, out, 55, returned, STATUS_INFO_LENGTH_MISMATCH),
            (original, out, 57, returned, STATUS_INFO_LENGTH_MISMATCH),
            (original, out, 64, returned, STATUS_INFO_LENGTH_MISMATCH),
            (original, out, 55, out, STATUS_INFO_LENGTH_MISMATCH),
            (original, 0, 56, returned, STATUS_ACCESS_VIOLATION),
            (original, 0, 55, returned, STATUS_ACCESS_VIOLATION),
            (0x1234, out, 55, returned, STATUS_INVALID_HANDLE),
            (0x1234, out, 56, returned, STATUS_INVALID_HANDLE),
            (
                0x1234,
                out + 1,
                56,
                returned,
                if wow {
                    STATUS_INVALID_HANDLE
                } else {
                    STATUS_DATATYPE_MISALIGNMENT
                },
            ),
            (
                0x1234,
                out,
                56,
                1,
                if wow {
                    STATUS_INVALID_HANDLE
                } else {
                    STATUS_ACCESS_VIOLATION
                },
            ),
        ];
        for (handle, address, length, length_at, wanted) in cases {
            let (status, bytes) = query(&mut h, handle, address, length, length_at);
            assert_eq!(status, wanted, "{arch} {handle:#x} {address:#x} {length}");
            let mut expected = [0xa5; 72];
            if wow && length_at >= out {
                let offset = (length_at - out) as usize;
                expected[offset..offset + 4].fill(0);
            }
            assert_eq!(bytes, expected);
        }

        let cases = [
            (original | 3, out, returned, 0u32, 0x001f0003u32),
            (alias, out, 0, 3, 0),
            (original, out, out, 0, 0x001f0003),
            (original, out, out + 4, 0, 0x001f0003),
            (original, out, out + 1, 0, 0x001f0003),
            (original, out + 1, returned, 0, 0x001f0003),
            (original, out, 1, 0, 0x001f0003),
        ];
        for (handle, address, length_at, attributes, access) in cases {
            let (status, bytes) = query(&mut h, handle, address, 56, length_at);
            let wanted = if !wow && address == out + 1 {
                STATUS_DATATYPE_MISALIGNMENT
            } else if !wow && length_at == 1 {
                STATUS_ACCESS_VIOLATION
            } else {
                STATUS_SUCCESS
            };
            assert_eq!(
                status, wanted,
                "{arch} {handle:#x} {address:#x} {length_at:#x}"
            );
            let mut expected = [0xa5; 72];
            if status == STATUS_SUCCESS {
                let start = (address - out) as usize;
                expected[start..start + 56].fill(0);
                for (field, value) in expected[start..start + 16]
                    .chunks_exact_mut(4)
                    .zip([attributes, access, 2, 3])
                {
                    field.copy_from_slice(&value.to_le_bytes());
                }
                if length_at >= out {
                    let offset = (length_at - out) as usize;
                    expected[offset..offset + 4].copy_from_slice(&56u32.to_le_bytes());
                }
            }
            assert_eq!(bytes, expected);
        }

        for pseudo in [CURRENT_PROCESS, CURRENT_THREAD] {
            let (status, bytes) = query(&mut h, arch.ptr(pseudo), out, 56, returned);
            assert_eq!(status, STATUS_SUCCESS, "{arch} {pseudo:#x}");
            assert_eq!(bytes[..8], [0, 0, 0, 0, 0xff, 0xff, 0x1f, 0x00]);
        }

        let objects = &mut h.process.state_mut().objects;
        assert!(objects.set_flags(alias, 2, 0));
        assert!(objects.close(alias).unwrap().is_none());
        let (status, bytes) = query(&mut h, original, out, 56, returned);
        assert_eq!(status, STATUS_SUCCESS);
        assert_eq!(bytes[8..16], [1, 0, 0, 0, 2, 0, 0, 0]);
        assert!(h.process.state_mut().objects.release(event).is_none());
        assert!(matches!(
            h.process.state_mut().objects.close(original).unwrap(),
            Some(Object::Event { .. })
        ));
    }
}

#[test]
fn object_basic_query_replays_60_native_guard_and_copyback_cases() {
    use crate::user::mm::PAGE_SIZE;
    const ROWS: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/docs/specifications/windows/native-object-handle-flags/native-object-basic-guard-29708.txt"
    ));
    // Modes: 0 = writable, 2 = writable guard, 3 = read-only guard,
    // 4 = read-only, 5 = crosses into a no-access page.
    let cases = [
        (0, 2, 56, true),
        (0, 2, 55, true),
        (0, 2, 56, false),
        (0, 3, 56, true),
        (0, 3, 55, true),
        (0, 3, 56, false),
        (0, 4, 56, true),
        (0, 4, 55, true),
        (0, 4, 56, false),
        (2, 2, 56, true),
        (2, 2, 55, true),
        (2, 2, 0, true),
        (2, 2, 56, false),
        (3, 2, 56, true),
        (4, 2, 56, true),
        (5, 0, 56, true),
        (5, 0, 55, true),
        (5, 0, 56, false),
        (0, 5, 56, true),
        (0, 5, 55, true),
    ];
    let prepare = |h: &mut Harness, base, mode, distance, byte| {
        let p = h.process.state_mut();
        p.vm.protect(base, 2 * PAGE_SIZE, prot::READWRITE).unwrap();
        p.space
            .wr(base, &vec![byte; 2 * PAGE_SIZE as usize])
            .unwrap();
        let (observe, address, protection) = match mode {
            0 => (base, base, prot::READWRITE),
            2 => (base, base, prot::READWRITE | prot::GUARD),
            3 => (base, base, prot::READONLY | prot::GUARD),
            4 => (base, base, prot::READONLY),
            5 => (
                base + PAGE_SIZE,
                base + PAGE_SIZE - distance,
                prot::NOACCESS,
            ),
            _ => unreachable!(),
        };
        p.vm.protect(observe, PAGE_SIZE, protection).unwrap();
        (address, observe)
    };
    for arch in WinArch::ALL {
        let mut h = Harness::new(arch);
        let out_base = h.base;
        let ret_base = out_base + 2 * PAGE_SIZE;
        let objects = &mut h.process.state_mut().objects;
        let event = objects.create(Object::Event {
            manual: false,
            signaled: 0,
        });
        let handle = u64::from(objects.open_access(event, false, 0x001f0003).unwrap());
        let heading = match arch {
            WinArch::Arm64 => "10.0.29708 arm64 ",
            WinArch::X64 => "10.0.29708 x64 ",
            WinArch::X86 => "10.0.29708 x86 ",
        };
        let mut rows = ROWS
            .lines()
            .skip_while(|row| !row.starts_with(heading))
            .skip(1)
            .take_while(|row| !row.starts_with("10.0.29708 "));
        for (index, (out_mode, ret_mode, length, valid)) in cases.into_iter().enumerate() {
            let words: Vec<_> = rows.next().unwrap().split_whitespace().collect();
            assert_eq!(words.len(), 7);
            assert_eq!(words[0].parse::<usize>().unwrap(), index);
            let (output, out_page) = prepare(&mut h, out_base, out_mode, 16, 0xa5);
            let (returned, ret_page) = prepare(&mut h, ret_base, ret_mode, 2, 0xbb);
            let queried = if valid { handle } else { 0x1234 };
            let status = h.invoke_api("NtQueryObject", &[queried, 0, output, length, returned]);
            let p = h.process.state_mut();
            let protections = [out_page, ret_page].map(|page| p.vm.query(page).unwrap().protect);
            p.vm.protect(out_base, 4 * PAGE_SIZE, prot::READWRITE)
                .unwrap();
            let observed = [
                status,
                protections[0],
                protections[1],
                p.space.u32(returned).unwrap(),
                p.space.u32(output).unwrap(),
                p.space.u32(output + 4).unwrap(),
            ];
            let expected: Vec<_> = words[1..]
                .iter()
                .map(|word| u32::from_str_radix(word, 16).unwrap())
                .collect();
            assert_eq!(
                observed,
                expected.as_slice(),
                "{arch} class 0 guard case {index}"
            );
        }
        assert!(rows.next().is_none());
    }
}
