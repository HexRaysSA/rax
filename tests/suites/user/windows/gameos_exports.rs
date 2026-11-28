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

fn invoke(p: &mut Proc, thread: &mut Thread, api: &'static Api, args: [u64; 6]) -> ApiResult {
    let sp = thread.cpu.sp() - 0x100;
    for (reg, value) in [1, 2, 8, 9].into_iter().zip(args) {
        thread.cpu.set_gpr(reg, value);
    }
    p.space.w64(sp + 0x28, args[4]).unwrap();
    p.space.w64(sp + 0x30, args[5]).unwrap();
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
