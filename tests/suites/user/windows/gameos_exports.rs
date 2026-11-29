use rax::user::windows::{
    WinArch, WindowsConfig, WindowsProcess,
    dll::BuiltinDll,
    hle::{Api, ApiResult, Ctx, Export, Flow, Value},
    loader::{SymRef, builtin, load_dll, lookup},
    memory::Mem,
    process::{Proc, Thread},
    traps::Trap,
};

const CHAD: &str = r"C:\Windows\System32\chad.dll";
const XPAL: &str = r"C:\Windows\System32\XPAL.DLL";
const NEW_XPAL: &str = r"C:\newer\xpal.dll";
const DSP_SYMBOL: &[u8] = b"XDspConnectWithMaximumStreamLimit";
const VERSION_SYMBOL: &[u8] = b"XpalGetTitleOsInformation";
const OLD_DSP_EXPORTS: &[&[Export]] =
    &[&[Export::forward("XDspConnect", "KERNELBASE.GetLastError")]];
const OLD_XPAL_EXPORTS: &[&[Export]] = &[&[Export::forward(
    "XpalGetConsoleMode",
    "KERNELBASE.GetLastError",
)]];
const NEW_XPAL_EXPORTS: &[&[Export]] = &[&[Export::forward(
    "XpalGetTitleOsInformation",
    "KERNELBASE.GetLastError",
)]];

fn process(analysis: bool) -> WindowsProcess {
    let mut config = super::config(super::binary("x64"));
    config.gameos = true;
    config.gameos_analysis = analysis;
    config.version.major = 10;
    config.version.minor = 9;
    config.version.build = 0x1_65f4;
    supply(&mut config, CHAD, 0x1_8000_0000, OLD_DSP_EXPORTS);
    supply(&mut config, XPAL, 0x1_8010_0000, OLD_XPAL_EXPORTS);
    supply(&mut config, NEW_XPAL, 0x1_8020_0000, NEW_XPAL_EXPORTS);
    WindowsProcess::spawn(config).unwrap()
}

fn supply(
    config: &mut WindowsConfig,
    path: &'static str,
    base: u64,
    exports: &'static [&'static [Export]],
) {
    let name = path.rsplit('\\').next().unwrap();
    let dll = BuiltinDll {
        name,
        display: name,
        subsystem: 3,
        exports,
    };
    let image = builtin::build(&dll, WinArch::X64, base, &[]);
    config
        .supplied_dlls
        .insert(path.to_owned(), image.bytes.into());
}

fn name(name: &[u8]) -> SymRef {
    SymRef::Name(name.to_vec(), Some(0))
}

fn adapter(p: &mut Proc, path: &str, symbol: &[u8]) -> &'static Api {
    let module = load_dll(p, path).unwrap();
    let address = lookup(p, module, &name(symbol)).unwrap().unwrap();
    let Some(Trap::Entry(api)) = p.traps.lookup(address) else {
        panic!("expected an API trap at {address:#x}");
    };
    api
}

fn invoke<const N: usize>(
    p: &mut Proc,
    thread: &mut Thread,
    api: &'static Api,
    args: [u64; N],
) -> ApiResult {
    let sp = thread.cpu.sp() - 0x100;
    match p.arch {
        WinArch::X64 => {
            for (reg, value) in [1, 2, 8, 9].into_iter().zip(args) {
                thread.cpu.set_gpr(reg, value);
            }
            for (index, value) in args.into_iter().skip(4).enumerate() {
                p.space.w64(sp + 0x28 + 8 * index as u64, value).unwrap();
            }
        }
        WinArch::X86 => {
            for (index, value) in args.into_iter().enumerate() {
                p.space
                    .w32(sp + 4 + 4 * index as u64, value as u32)
                    .unwrap();
            }
        }
        WinArch::Arm64 => {
            for (reg, value) in args.into_iter().take(8).enumerate() {
                thread.cpu.set_gpr(reg, value);
            }
            for (index, value) in args.into_iter().skip(8).enumerate() {
                p.space.w64(sp + 8 * index as u64, value).unwrap();
            }
        }
    }
    (api.imp)(&mut Ctx {
        p,
        t: thread,
        api,
        entry_pc: 0,
        entry_sp: sp,
        ret_addr: 0,
        cursor: sp,
    })
}

#[test]
fn only_missing_named_exports_of_the_designated_native_modules_are_adapted() {
    for analysis in [false, true] {
        let mut process = process(analysis);
        let p = process.state_mut();
        let chad = load_dll(p, CHAD).unwrap();
        let xpal = load_dll(p, XPAL).unwrap();
        let new_xpal = load_dll(p, NEW_XPAL).unwrap();
        let kernelbase = load_dll(p, "kernelbase.dll").unwrap();
        let native_target = lookup(p, kernelbase, &name(b"GetLastError"))
            .unwrap()
            .unwrap();

        for (module, symbol, api_name) in [
            (
                chad,
                DSP_SYMBOL,
                "chad.dll!XDspConnectWithMaximumStreamLimit",
            ),
            (xpal, VERSION_SYMBOL, "xpal.dll!XpalGetTitleOsInformation"),
        ] {
            let resolved = lookup(p, module, &name(symbol)).unwrap();
            assert_eq!(resolved.is_some(), analysis);
            if let Some(address) = resolved {
                assert!(
                    matches!(p.traps.lookup(address), Some(Trap::Entry(found)) if found.name == api_name)
                );
                assert_eq!(lookup(p, module, &name(symbol)).unwrap(), Some(address));
            }
            assert_eq!(
                lookup(p, module, &SymRef::Ordinal(1)).unwrap(),
                Some(native_target)
            );
            assert_eq!(lookup(p, module, &SymRef::Ordinal(6)).unwrap(), None);
        }
        assert_eq!(lookup(p, xpal, &name(DSP_SYMBOL)).unwrap(), None);
        assert_eq!(
            lookup(p, new_xpal, &name(VERSION_SYMBOL)).unwrap(),
            Some(native_target)
        );
    }
}

#[test]
fn title_os_information_returns_the_guest_version_fields() {
    let mut process = process(true);
    let p = process.state_mut();
    let mut thread = p.threads.pop_first().unwrap().1;
    let api = adapter(p, XPAL, VERSION_SYMBOL);
    let result = invoke(p, &mut thread, api, [0; 6]).unwrap();
    assert!(matches!(
        result,
        Flow::Ret(Value::I64(0x000a_0009_65f4_0000))
    ));
}

#[test]
fn offline_winsock_catalog_is_mounted_only_for_gameos_analysis() {
    for analysis in [false, true] {
        let mut process = process(analysis);
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let contract = "api-ms-win-core-registry-l1-1-0.dll";
        let open = adapter(p, contract, b"RegOpenKeyExW");
        let path = thread.cpu.sp() - 0x400;
        let result_handle = path + 0x90;
        let value_name = path + 0xc0;
        let value = path + 0x100;
        let size = value + 4;
        p.space
            .put_wstr(
                path,
                &r"System\CurrentControlSet\Services\WinSock2\Parameters"
                    .encode_utf16()
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let result = invoke(
            p,
            &mut thread,
            open,
            [0xffff_ffff_8000_0002, path, 0, 0x20019, result_handle, 0],
        )
        .unwrap();
        if !analysis {
            assert!(matches!(result, Flow::Ret(Value::Int(2))));
            continue;
        }
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        let key = p.space.u64(result_handle).unwrap();
        let query = adapter(p, contract, b"RegQueryValueExA");
        p.space
            .wr(value_name, b"WinSock_Registry_Version\0")
            .unwrap();
        p.space.w32(size, 4).unwrap();
        let result = invoke(p, &mut thread, query, [key, value_name, 0, 0, value, size]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        assert_eq!(p.space.u32(size).unwrap(), 4);
        assert_eq!(p.space.bytes(value, 4).unwrap(), b"2.0\0");
        let close = adapter(p, contract, b"RegCloseKey");
        let result = invoke(p, &mut thread, close, [key, 0, 0, 0, 0, 0]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
    }
}

#[test]
fn process_mitigation_query_reports_guest_policy_and_checks_the_output_size() {
    for architecture in ["x64", "x86", "arm64"] {
        let config = super::config(super::binary(architecture));
        let mut process = WindowsProcess::spawn(config).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let query = adapter(p, "kernel32.dll", b"GetProcessMitigationPolicy");
        let last_error = adapter(p, "kernelbase.dll", b"GetLastError");
        let out = thread.cpu.sp() - 0x200;
        let current = p.arch.ptr(u64::MAX);
        for (policy, len, ok, error) in [(6, 8, 0, 87), (5, 4, 0, 50), (6, 4, 1, 50)] {
            p.space.w64(out, u64::MAX).unwrap();
            let result = invoke(p, &mut thread, query, [current, policy, out, len, 0, 0]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(value)) if value == ok));
            assert_eq!(
                p.space.u32(out).unwrap(),
                if ok == 1 { 0 } else { u32::MAX }
            );
            assert_eq!(p.space.u32(out + 4).unwrap(), u32::MAX);
            let result = invoke(p, &mut thread, last_error, [0; 6]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(value)) if value == error));
        }
    }
}

#[test]
fn version_queries_report_guest_version_for_ansi_and_wide_records() {
    for architecture in ["x64", "x86", "arm64"] {
        let mut config = super::config(super::binary(architecture));
        config.version.major = 10;
        config.version.minor = 3;
        config.version.build = 26100;
        let product = config.version.product_type;
        let mut process = WindowsProcess::spawn(config).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let last_error = adapter(p, "kernelbase.dll", b"GetLastError");
        let out = thread.cpu.sp() - 0x300;
        for (symbol, base_size, terminator_size) in
            [(b"GetVersionExA", 148, 1), (b"GetVersionExW", 276, 2)]
        {
            let query = adapter(p, "api-ms-win-core-sysinfo-l1-1-0.dll", symbol);
            assert!(std::ptr::eq(query, adapter(p, "kernel32.dll", symbol)));
            for size in [base_size - 1, base_size, base_size + 8] {
                p.space.wr(out, &[0xa5; 285]).unwrap();
                p.space.w32(out, size).unwrap();
                let result = invoke(p, &mut thread, query, [out, 0, 0, 0, 0, 0]).unwrap();
                if size < base_size {
                    assert!(matches!(result, Flow::Ret(Value::Int(0))));
                    assert_eq!(p.space.u32(out + 4).unwrap(), 0xa5a5_a5a5);
                    let error = invoke(p, &mut thread, last_error, [0; 6]).unwrap();
                    assert!(matches!(error, Flow::Ret(Value::Int(122))));
                    continue;
                }
                assert!(matches!(result, Flow::Ret(Value::Int(1))));
                for (offset, expected) in [(0, size), (4, 10), (8, 3), (12, 26100), (16, 2)] {
                    assert_eq!(p.space.u32(out + offset).unwrap(), expected);
                }
                assert_eq!(
                    p.space.bytes(out + 20, terminator_size + 1).unwrap(),
                    [0, 0, 0xa5][2 - terminator_size..]
                );
                if size > base_size {
                    assert_eq!(
                        p.space.bytes(out + u64::from(base_size), 8).unwrap(),
                        [0, 0, 0, 0, 0, 0, product, 0]
                    );
                }
                assert_eq!(p.space.u8(out + u64::from(size)).unwrap(), 0xa5);
            }
        }
    }
}

#[test]
fn thread_priority_is_per_thread_and_requires_the_requested_access() {
    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let create = adapter(p, "kernelbase.dll", b"CreateThread");
        let contract = "api-ms-win-core-processthreads-l1-1-1.dll";
        let set = adapter(p, contract, b"SetThreadPriority");
        let get = adapter(p, "kernel32.dll", b"GetThreadPriority");
        let last_error = adapter(p, "kernelbase.dll", b"GetLastError");
        let current = p.arch.ptr(u64::MAX - 1);
        let start = thread.start;
        let Flow::Ret(Value::Int(worker)) =
            invoke(p, &mut thread, create, [0, 0, start, 0, 4, 0]).unwrap()
        else {
            panic!("CreateThread did not return a handle");
        };
        let id = p.objects.id(worker).unwrap();
        let query_handle = u64::from(p.objects.open_access(id, false, 0x0800).unwrap());
        let set_handle = u64::from(p.objects.open_access(id, false, 0x0400).unwrap());

        let priority = u64::from(-2i32 as u32);
        for (api, handle, value, expected) in [
            (get, worker, 0, 0),
            (set, set_handle, priority, 1),
            (get, query_handle, 0, priority),
            (get, current, 0, 0),
            (set, query_handle, 1, 0),
            (last_error, 0, 0, 5),
            (get, set_handle, 0, 0x7fff_ffff),
            (last_error, 0, 0, 5),
            (set, worker, 3, 0),
            (last_error, 0, 0, 87),
            (get, worker, 0, priority),
            (get, 0, 0, 0x7fff_ffff),
            (last_error, 0, 0, 6),
        ] {
            let result = invoke(p, &mut thread, api, [handle, value, 0, 0, 0, 0]).unwrap();
            assert!(
                matches!(result, Flow::Ret(Value::Int(value)) if value == expected),
                "{architecture} {} {handle:#x}",
                api.name
            );
        }
    }
}

#[test]
fn thread_group_affinity_uses_the_single_guest_processor_and_guest_layout() {
    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let contract = "api-ms-win-core-processtopology-l1-1-0.dll";
        let get = adapter(p, contract, b"GetThreadGroupAffinity");
        let set = adapter(p, contract, b"SetThreadGroupAffinity");
        let last_error = adapter(p, "kernel32.dll", b"GetLastError");
        let current = p.arch.ptr(u64::MAX - 1);
        let width = p.arch.ptr_size();
        let size = width as usize + 8;
        let requested = thread.cpu.sp() - 0x200;
        let previous = requested + 32;
        p.space.wr(requested, &[0xa5; 17]).unwrap();
        p.space.wr(previous, &[0xa5; 17]).unwrap();
        let result = invoke(p, &mut thread, get, [current, requested, 0, 0, 0, 0]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(1))));
        assert_eq!(p.space.u8(requested).unwrap(), 1);
        assert_eq!(
            p.space.bytes(requested + 1, size - 1).unwrap(),
            [0; 15][..size - 1]
        );
        assert_eq!(p.space.u8(requested + size as u64).unwrap(), 0xa5);

        for (mask, group, expected) in [(0, 0, 0), (2, 0, 0), (1, 1, 0), (1, 0, 1)] {
            p.space.wptr(requested, width, mask).unwrap();
            p.space.w16(requested + width, group).unwrap();
            let result =
                invoke(p, &mut thread, set, [current, requested, previous, 0, 0, 0]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(value)) if value == expected));
            if expected == 0 {
                let result = invoke(p, &mut thread, last_error, [0; 6]).unwrap();
                assert!(matches!(result, Flow::Ret(Value::Int(87))));
                assert_eq!(p.space.u8(previous).unwrap(), 0xa5);
            }
        }
        assert_eq!(
            p.space.bytes(previous, size).unwrap(),
            p.space.bytes(requested, size).unwrap()
        );
        assert_eq!(p.space.u8(previous + size as u64).unwrap(), 0xa5);
    }
}

#[test]
fn open_thread_uses_the_thread_object_and_applies_access_and_inheritance() {
    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let open = adapter(
            p,
            "api-ms-win-core-processthreads-l1-1-0.dll",
            b"OpenThread",
        );
        assert!(std::ptr::eq(
            open,
            adapter(p, "kernel32.dll", b"OpenThread")
        ));
        let close = adapter(p, "kernelbase.dll", b"CloseHandle");
        let last_error = adapter(p, "kernelbase.dll", b"GetLastError");
        let tid = u64::from(thread.tid);
        let count = p.objects.handle_count();

        for (requested, inherit, grant) in [(0x40, 1, 0x840), (0x001f_ffff, 0, 0x001f_ffff)] {
            let Flow::Ret(Value::Int(handle)) =
                invoke(p, &mut thread, open, [requested, inherit, tid, 0, 0, 0]).unwrap()
            else {
                panic!("OpenThread did not return an integer");
            };
            assert_eq!(p.objects.id(handle), Some(thread.obj));
            assert_eq!(p.objects.access(handle), Some(grant));
            assert_eq!(p.objects.flags(handle), Some(inherit as u32));
            let result = invoke(p, &mut thread, close, [handle, 0, 0, 0, 0, 0]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(1))));
        }

        for (requested, target, error) in [(0x40, 0, 87), (0, tid, 5)] {
            let result = invoke(p, &mut thread, open, [requested, 0, target, 0, 0, 0]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(0))));
            let result = invoke(p, &mut thread, last_error, [0; 6]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(value)) if value == error));
        }
        assert_eq!(p.objects.handle_count(), count);
    }
}

#[test]
fn precise_system_time_writes_a_utc_filetime_in_the_guest_abi() {
    use std::time::{SystemTime, UNIX_EPOCH};

    // UTC Unix epoch expressed in 100 ns intervals from 1601-01-01.
    const EPOCH: u64 = 116_444_736_000_000_000;
    let now = || {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        EPOCH + u64::try_from(nanos / 100).unwrap()
    };
    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let symbol = b"GetSystemTimePreciseAsFileTime";
        let api = adapter(p, "api-ms-win-core-sysinfo-l1-2-0.dll", symbol);
        assert!(std::ptr::eq(api, adapter(p, "kernel32.dll", symbol)));
        let out = thread.cpu.sp() - 0x204;
        p.space.wr(out, &[0xa5; 9]).unwrap();
        let before = now();
        let result = invoke(p, &mut thread, api, [out, 0, 0, 0, 0, 0]).unwrap();
        let after = now();
        assert!(matches!(result, Flow::Ret(Value::None)));
        let timestamp = p.space.u64(out).unwrap();
        assert!(
            (before..=after).contains(&timestamp),
            "{architecture}: {timestamp}"
        );
        assert_eq!(p.space.u8(out + 8).unwrap(), 0xa5);
    }
}

#[test]
fn portable_nls_returns_the_guest_region_and_locale() {
    use rax::user::windows::{layout::offsets, nt::error::*};

    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let out = thread.cpu.sp() - 0x204;
        let last_error = thread.teb + offsets(p.arch).teb_last_error;
        let contract = "api-ms-win-core-localization-l1-2-0.dll";
        let geo = adapter(
            p,
            "api-ms-win-core-localization-l1-2-3.dll",
            b"GetUserDefaultGeoName",
        );
        let locale = adapter(p, contract, b"GetUserDefaultLocaleName");
        let convert = adapter(p, contract, b"LocaleNameToLCID");
        for (symbol, api) in [
            (b"GetUserDefaultGeoName".as_slice(), geo),
            (b"GetUserDefaultLocaleName".as_slice(), locale),
            (b"LocaleNameToLCID".as_slice(), convert),
        ] {
            assert!(std::ptr::eq(api, adapter(p, "kernel32.dll", symbol)));
        }
        let mut call = |p: &mut Proc, api, ptr, arg| {
            let result = invoke(p, &mut thread, api, [ptr, arg, 0, 0, 0, 0]).unwrap();
            let Flow::Ret(Value::Int(value)) = result else {
                panic!("expected an integer result from {}", api.name);
            };
            value
        };
        assert_eq!(call(p, geo, 0, 0), 4);
        assert_eq!(call(p, geo, 0, 4), 0);
        assert_eq!(p.space.u32(last_error).unwrap(), ERROR_INVALID_PARAMETER);
        p.space.wr(out, &[0xa5; 14]).unwrap();
        assert_eq!(call(p, geo, out, 3), 0);
        assert_eq!(p.space.u32(last_error).unwrap(), ERROR_INSUFFICIENT_BUFFER);
        assert_eq!(p.space.u16(out).unwrap(), 0xa5a5);
        assert_eq!(call(p, geo, out, 4), 4);
        assert_eq!(p.space.wunits(out, 4).unwrap(), [0x30, 0x30, 0x31, 0]);
        assert_eq!(p.space.u16(out + 8).unwrap(), 0xa5a5);

        assert_eq!(call(p, locale, out, 3), 0);
        assert_eq!(p.space.u32(last_error).unwrap(), ERROR_CANNOT_COPY);
        assert_eq!(p.space.wunits(out, 3).unwrap(), [0x65, 0x6e, 0]);
        assert_eq!(call(p, locale, out, 6), 6);
        assert_eq!(
            p.space.wunits(out, 6).unwrap(),
            [0x65, 0x6e, 0x2d, 0x55, 0x53, 0]
        );
        assert_eq!(p.space.u16(out + 12).unwrap(), 0xa5a5);
        assert_eq!(call(p, convert, out, 0), 0x0409);
        assert_eq!(call(p, convert, 0, 0), 0x0409);
        assert_eq!(call(p, convert, out, 1), 0);
        assert_eq!(p.space.u32(last_error).unwrap(), ERROR_INVALID_PARAMETER);
        p.space.put_wstr(out, &[0x45, 0x4e]).unwrap();
        assert_eq!(call(p, convert, out, 0), 0x0409);
        assert_eq!(call(p, convert, out, 0x0800_0000), 0x0009);
        p.space.put_wstr(out, &[]).unwrap();
        assert_eq!(call(p, convert, out, 0), 0x007f);
    }
}

#[test]
fn portable_gameos_reports_the_gameinput_device_absent() {
    use rax::user::windows::{hle::ApiErr, layout::offsets, nt::error::ERROR_FILE_NOT_FOUND};

    for gameos in [false, true] {
        let mut config = super::config(super::binary("x64"));
        config.gameos = gameos;
        let mut process = WindowsProcess::spawn(config).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let api = adapter(p, "api-ms-win-core-file-l1-1-0.dll", b"CreateFileW");
        let name = thread.cpu.sp() - 0x204;
        let last_error = thread.teb + offsets(p.arch).teb_last_error;
        let handles = p.objects.handle_count();
        p.space
            .put_wstr(name, &r"\\.\xBoXgIp".encode_utf16().collect::<Vec<_>>())
            .unwrap();
        let args = [name, 0xc000_0000, 3, 0, 3, 0, 0];
        let result = invoke(p, &mut thread, api, args);
        if gameos {
            assert!(matches!(result, Ok(Flow::Ret(Value::Int(u64::MAX)))));
            assert_eq!(p.space.u32(last_error).unwrap(), ERROR_FILE_NOT_FOUND);
            p.space
                .put_wstr(name, &r"\\.\XboxGIP0".encode_utf16().collect::<Vec<_>>())
                .unwrap();
            assert!(matches!(
                invoke(p, &mut thread, api, args),
                Err(ApiErr::Unimplemented(_))
            ));
        } else {
            assert!(matches!(result, Err(ApiErr::Unimplemented(_))));
        }
        assert_eq!(p.objects.handle_count(), handles);
    }
}

#[test]
fn sid_exports_allocate_exact_layout_and_share_the_guest_process_heap() {
    use rax::user::windows::{layout::offsets, nt::error::ERROR_INVALID_SID};

    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let contract = "api-ms-win-security-base-l1-1-0.dll";
        let allocate = adapter(p, contract, b"AllocateAndInitializeSid");
        let native_allocate = adapter(p, "ntdll.dll", b"RtlAllocateAndInitializeSid");
        let validate = adapter(p, contract, b"IsValidSid");
        let native_validate = adapter(p, "ntdll.dll", b"RtlValidSid");
        let free = adapter(p, contract, b"FreeSid");
        assert!(std::ptr::eq(free, adapter(p, "ntdll.dll", b"RtlFreeSid")));
        let local_free = adapter(p, "kernelbase.dll", b"LocalFree");
        let authority = thread.cpu.sp() - 0x260;
        let out = authority + 16;
        let width = p.arch.ptr_size();
        let last_error = thread.teb + offsets(p.arch).teb_last_error;
        let mut args = [
            authority,
            8,
            90,
            1,
            320,
            0,
            0xffff,
            128,
            42,
            0xfedc_ba98,
            out,
        ];
        p.space.wr(authority, &[1, 2, 3, 4, 5, 6]).unwrap();
        p.space.wptr(out, width, 0xf00d).unwrap();
        p.space.w8(out + width, 0xa5).unwrap();

        args[1] = 9;
        let result = invoke(p, &mut thread, allocate, args).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        assert_eq!(p.space.u32(last_error).unwrap(), ERROR_INVALID_SID);
        assert_eq!(p.space.ptr(out, width).unwrap(), 0xf00d);

        args[1] = 8;
        let result = invoke(p, &mut thread, allocate, args).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(1))));
        let sid = p.space.ptr(out, width).unwrap();
        assert_eq!(p.heaps.size(p.process_heap, sid), Ok(40));
        assert_eq!(p.space.u8(out + width).unwrap(), 0xa5);
        assert_eq!(p.space.bytes(sid, 8).unwrap(), [1, 8, 1, 2, 3, 4, 5, 6]);
        for (index, expected) in args[2..10].iter().enumerate() {
            assert_eq!(
                p.space.u32(sid + 8 + 4 * index as u64).unwrap(),
                *expected as u32
            );
        }
        let result = invoke(p, &mut thread, validate, [sid]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(1))));
        let result = invoke(p, &mut thread, validate, [1]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        assert_eq!(p.space.u32(last_error).unwrap(), ERROR_INVALID_SID);
        p.space.w8(sid, 0x21).unwrap();
        let result = invoke(p, &mut thread, native_validate, [sid]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(1))));
        let result = invoke(p, &mut thread, local_free, [sid]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        assert!(p.heaps.size(p.process_heap, sid).is_err());

        args[1] = 0;
        let result = invoke(p, &mut thread, native_allocate, args).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        let sid = p.space.ptr(out, width).unwrap();
        assert_eq!(p.heaps.size(p.process_heap, sid), Ok(8));
        let result = invoke(p, &mut thread, free, [sid]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        assert!(p.heaps.size(p.process_heap, sid).is_err());
    }
}

#[test]
fn completion_port_waits_deliver_fifo_packets_and_observe_handle_closure() {
    use rax::host::time::Instant;
    use rax::user::windows::{layout::offsets, nt::error::*, objects::Object, sync};

    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let contract = "api-ms-win-core-io-l1-1-0.dll";
        let create = adapter(p, contract, b"CreateIoCompletionPort");
        let post = adapter(p, contract, b"PostQueuedCompletionStatus");
        let get = adapter(p, contract, b"GetQueuedCompletionStatus");
        assert!(std::ptr::eq(
            get,
            adapter(p, "kernel32.dll", b"GetQueuedCompletionStatus")
        ));
        let invalid = p.arch.ptr(u64::MAX);
        let result = invoke(p, &mut thread, create, [invalid, 0, 0, 0]).unwrap();
        let Flow::Ret(Value::Int(port)) = result else {
            panic!("expected a completion port handle");
        };
        assert!(matches!(
            p.objects.get(port),
            Some(Object::CompletionPort { concurrency: 1, queue }) if queue.is_empty()
        ));
        assert_eq!(p.objects.access(port), Some(0x1f0003));
        let base = thread.cpu.sp() - 0x280;
        let (bytes, key, overlap) = (base, base + 16, base + 32);
        let width = p.arch.ptr_size();
        let last_error = thread.teb + offsets(p.arch).teb_last_error;
        let args = [port, bytes, key, overlap, 0];
        p.space.w64(bytes, 0xa5a5_a5a5_1234_5678).unwrap();
        p.space.wptr(key, width, 0xfedc).unwrap();
        p.space.wptr(overlap, width, 0xabc).unwrap();
        let result = invoke(p, &mut thread, get, args).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        assert_eq!(p.space.u32(last_error).unwrap(), WAIT_TIMEOUT);
        assert_eq!(p.space.u32(bytes).unwrap(), 0x1234_5678);
        assert_eq!(p.space.ptr(key, width).unwrap(), 0xfedc);
        assert_eq!(p.space.ptr(overlap, width).unwrap(), 0);

        for (count, completion_key) in [(123, 0x1_0000_2345), (321, 0x2_0000_1234)] {
            let result = invoke(p, &mut thread, post, [port, count, completion_key, 1]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(1))));
        }
        // Failed output probing leaves the first packet queued.
        assert!(invoke(p, &mut thread, get, [port, 1, key, overlap, 0]).is_err());
        for (count, completion_key) in [(123, 0x1_0000_2345), (321, 0x2_0000_1234)] {
            let result = invoke(p, &mut thread, get, args).unwrap();
            assert!(matches!(result, Flow::Ret(Value::Int(1))));
            assert_eq!(p.space.u32(bytes).unwrap(), count);
            assert_eq!(p.space.u32(bytes + 4).unwrap(), 0xa5a5_a5a5);
            assert_eq!(p.space.ptr(key, width).unwrap(), p.arch.ptr(completion_key));
            assert_eq!(p.space.ptr(overlap, width).unwrap(), 1);
        }

        let result = invoke(
            p,
            &mut thread,
            get,
            [port, bytes, key, overlap, u32::MAX.into()],
        )
        .unwrap();
        let Flow::Block { wait, then } = result else {
            panic!("empty port should block an infinite dequeue");
        };
        let tid = thread.tid;
        sync::on_block(p, tid, &wait).unwrap();
        assert_eq!(
            sync::poll(p, tid, &wait, Instant::now(), false).unwrap(),
            None
        );
        p.objects.close(port).unwrap();
        let status = sync::poll(p, tid, &wait, Instant::now(), false)
            .unwrap()
            .unwrap();
        sync::on_cancel(p, tid, &wait).unwrap();
        let result = then(
            &mut Ctx {
                p,
                t: &mut thread,
                api: get,
                entry_pc: 0,
                entry_sp: 0,
                ret_addr: 0,
                cursor: 0,
            },
            status,
        )
        .unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        assert_eq!(p.space.u32(last_error).unwrap(), ERROR_ABANDONED_WAIT_0);
        assert_eq!(p.space.ptr(overlap, width).unwrap(), 0);
    }
}

#[test]
fn heap_contract_allocates_and_releases_fixed_global_memory() {
    for architecture in ["x64", "x86", "arm64"] {
        let mut process =
            WindowsProcess::spawn(super::config(super::binary(architecture))).unwrap();
        let p = process.state_mut();
        let mut thread = p.threads.pop_first().unwrap().1;
        let contract = "api-ms-win-core-heap-l2-1-0.dll";
        let allocate = adapter(p, contract, b"GlobalAlloc");
        let release = adapter(p, contract, b"GlobalFree");
        let result = invoke(p, &mut thread, allocate, [0x2040, 32, 0, 0, 0, 0]).unwrap();
        let Flow::Ret(Value::Int(address)) = result else {
            panic!("GlobalAlloc did not return a guest pointer");
        };
        assert_ne!(address, 0);
        assert_eq!(p.heaps.size(p.process_heap, address), Ok(32));
        assert_eq!(p.space.bytes(address, 32).unwrap(), [0; 32]);
        let args = [address, 0, 0, 0, 0, 0];
        let result = invoke(p, &mut thread, release, args).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        let result = invoke(p, &mut thread, release, args).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(value)) if value == address));
    }
}

#[test]
fn offline_dsp_validates_parameters_and_clears_the_connection_handle() {
    let mut process = process(true);
    let p = process.state_mut();
    let mut thread = p.threads.pop_first().unwrap().1;
    let api = adapter(p, CHAD, DSP_SYMBOL);
    let output = thread.cpu.sp() - 0x200;
    for (buffer, bytes, channels, handle, status) in [
        (1, 0x1_0000, 1, 0, 0x8000_4003),
        (0, 0x1_0000, 1, output, 0x8007_0057),
        (1, 0xffff, 1, output, 0x8007_0057),
        (1, 0x1f40_0001, 1, output, 0x8007_0057),
        (1, 0x1_0000, 3, output, 0x8007_0057),
        (1, 0x1_0000, 1, output, 0x8007_0002),
        (1, 0x1f40_0000, 2, output, 0x8007_0002),
    ] {
        p.space.w64(output, u64::MAX).unwrap();
        let args = [buffer, bytes, 0, 0, channels, handle];
        let result = invoke(p, &mut thread, api, args).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(value)) if value == status));
        assert_eq!(
            p.space.u64(output).unwrap(),
            if handle == 0 { u64::MAX } else { 0 }
        );
    }
    let result = invoke(p, &mut thread, api, [1, 0x1_0000, 0, 0, 1, 1]);
    assert!(result.is_err());
}

#[test]
fn appnotify_contracts_register_and_release_distinct_guest_callbacks() {
    for architecture in ["x64", "x86", "arm64"] {
        exercise_appnotify(architecture);
    }
}

fn exercise_appnotify(architecture: &str) {
    let mut config = super::config(super::binary(architecture));
    config.gameos = architecture == "x64";
    config.gameos_analysis = config.gameos;
    let mut process = WindowsProcess::spawn(config).unwrap();
    let p = process.state_mut();
    let mut thread = p.threads.pop_first().unwrap().1;
    let base_contract = "api-ms-win-core-psm-appnotify-l1-1-0.dll";
    let constrained_contract = "api-ms-win-core-psm-appnotify-l1-1-1.dll";
    let register = adapter(p, base_contract, b"RegisterAppStateChangeNotification");
    let unregister = adapter(p, base_contract, b"UnregisterAppStateChangeNotification");
    let register_constrained = adapter(
        p,
        constrained_contract,
        b"RegisterAppConstrainedChangeNotification",
    );
    let unregister_constrained = adapter(
        p,
        constrained_contract,
        b"UnregisterAppConstrainedChangeNotification",
    );

    let heap = p.process_heap;
    let initial_blocks = p.heaps.blocks(heap);
    let output = thread.cpu.sp() - 0x200;
    let width = p.arch.ptr_size();
    p.space.w64(output, u64::MAX).unwrap();
    let result = invoke(p, &mut thread, register, [0, 0, output, 0, 0, 0]).unwrap();
    assert!(matches!(result, Flow::Ret(Value::Int(87))));
    assert_eq!(p.space.u64(output).unwrap(), u64::MAX);
    assert!(invoke(p, &mut thread, register, [1, 0, 1, 0, 0, 0]).is_err());
    assert_eq!(p.heaps.blocks(heap), initial_blocks);

    let mut registrations = [0; 2];
    for (index, api) in [register, register_constrained].into_iter().enumerate() {
        let context = index as u64;
        let result = invoke(p, &mut thread, api, [0x1234, context, output, 0, 0, 0]).unwrap();
        assert!(matches!(result, Flow::Ret(Value::Int(0))));
        let registration = p.space.ptr(output, width).unwrap();
        assert_eq!(p.heaps.owner(registration), Some(heap));
        assert_eq!(p.space.ptr(registration, width).unwrap(), 0x1234);
        assert_eq!(p.space.ptr(registration + width, width).unwrap(), context);
        registrations[index] = registration;
    }
    let [state, constrained] = registrations;
    assert_ne!(state, constrained);

    let result = invoke(p, &mut thread, unregister, [constrained, 0, 0, 0, 0, 0]).unwrap();
    assert!(matches!(result, Flow::Ret(Value::None)));
    assert_eq!(p.heaps.owner(constrained), Some(heap));
    for (api, registration) in [(unregister, state), (unregister_constrained, constrained)] {
        for _ in 0..2 {
            let result = invoke(p, &mut thread, api, [registration, 0, 0, 0, 0, 0]).unwrap();
            assert!(matches!(result, Flow::Ret(Value::None)));
            assert_eq!(p.heaps.owner(registration), None);
        }
    }
    assert_eq!(p.heaps.blocks(heap), initial_blocks);
}
