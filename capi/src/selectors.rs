//! Exercise the exported entry points even when the engine dependency has every guest.

use std::mem::MaybeUninit;
use std::ptr;

use crate::decode::rax_decode;
use crate::engine::{rax_engine_close, rax_engine_open};
use crate::oracle_batch::{RaxBatchItem, rax_analyze_batch, rax_decode_batch};
use crate::smir::{RaxSmirInstruction, rax_smir_lift_arm, rax_smir_lift_x64};
use crate::{RaxAnalysis, RaxArch, RaxDecoded, RaxStatus, rax_process_open_image};

#[test]
fn guest_selection_applies_to_execution_and_decode() {
    let arm = cfg!(feature = "guest-arm");
    let cases = [
        (RaxArch::X86, cfg!(feature = "guest-x86_64")),
        (RaxArch::Arm, arm),
        (RaxArch::Arm64, arm),
        (RaxArch::CortexM, arm),
        (RaxArch::Riscv64, cfg!(feature = "guest-riscv")),
        (RaxArch::Hexagon, cfg!(feature = "guest-hexagon")),
    ];

    for (arch, enabled) in cases {
        let expected = if enabled {
            RaxStatus::Ok
        } else {
            RaxStatus::Unsupported
        };

        let mut engine = ptr::null_mut();
        let status = rax_engine_open(arch as i32, 0, &mut engine);
        assert_eq!(status, expected, "{arch:?}");
        assert_eq!(!engine.is_null(), enabled);
        if enabled {
            rax_engine_close(engine);
        }

        let bytes = [0x90u8; 4];
        let mut decoded = MaybeUninit::<RaxDecoded>::uninit();
        let status = rax_decode(
            arch as i32,
            0,
            0,
            bytes.as_ptr().cast(),
            bytes.len(),
            decoded.as_mut_ptr(),
        );
        assert_eq!(status, expected, "{arch:?}");
    }
}

#[test]
fn only_selected_personalities_reach_the_image_loader() {
    use rax_engine::user::image::macho::MH_EXECUTE;

    let elf = include_bytes!("../../tests/fixtures/user/linux/bin/x86_64/hello");
    let pe = include_bytes!("../../tests/fixtures/user/windows/bin/x64/smoke.exe");
    let macho = crate::process::macho_fixture::image(false, &[0x90], false, MH_EXECUTE);

    for (name, image, enabled) in [
        ("linux", elf.as_slice(), cfg!(feature = "user-linux")),
        ("darwin", macho.as_slice(), cfg!(feature = "user-darwin")),
        ("windows", pe.as_slice(), cfg!(feature = "user-windows")),
    ] {
        let options = format!(r#"{{"personality":"{name}"}}"#);
        let mut process = ptr::null_mut();
        let status = rax_process_open_image(
            image.as_ptr(),
            image.len(),
            options.as_ptr().cast(),
            options.len(),
            ptr::null(),
            0,
            &mut process,
        );
        let expected = if enabled {
            RaxStatus::Ok
        } else {
            RaxStatus::Unsupported
        };
        assert_eq!(status, expected, "{name}");
        assert_eq!(!process.is_null(), enabled);
        if enabled {
            assert_eq!(crate::rax_process_close(process), RaxStatus::Ok);
        }
    }
}

#[test]
fn excluded_lifters_publish_no_operations() {
    let mut header = RaxSmirInstruction::default();
    let nop = [0x90u8];
    if !cfg!(feature = "guest-x86_64") {
        let status = rax_smir_lift_x64(
            0,
            nop.as_ptr().cast(),
            nop.len(),
            &mut header,
            ptr::null_mut(),
            0,
        );
        assert_eq!(status, RaxStatus::Unsupported);
        assert_eq!(header.op_count, 0);
    }

    if !cfg!(feature = "guest-arm") {
        let nop = 0xd503_201fu32.to_le_bytes();
        let status = rax_smir_lift_arm(
            RaxArch::Arm64 as i32,
            0,
            0,
            nop.as_ptr().cast(),
            nop.len(),
            &mut header,
            ptr::null_mut(),
            0,
        );
        assert_eq!(status, RaxStatus::Unsupported);
        assert_eq!(header.op_count, 0);
    }
}

#[test]
fn batch_status_distinguishes_excluded_and_unknown_guests() {
    let code = [0x90u8];
    let request = |arch| RaxBatchItem {
        bytes: code.as_ptr().cast(),
        len: code.len(),
        arch,
        mode: 0,
        pc: 0,
    };
    let items = [request(RaxArch::X86 as i32), request(-1)];
    let expected = if cfg!(feature = "guest-x86_64") {
        RaxStatus::Ok
    } else {
        RaxStatus::Unsupported
    };
    let mut decoded = [const { MaybeUninit::<RaxDecoded>::uninit() }; 2];
    let mut analyses = [const { MaybeUninit::<RaxAnalysis>::uninit() }; 2];
    let mut statuses = [RaxStatus::Arg; 2];

    let status = rax_decode_batch(
        items.as_ptr(),
        items.len(),
        2,
        decoded.as_mut_ptr().cast(),
        statuses.as_mut_ptr(),
    );
    assert_eq!(status, RaxStatus::Ok);
    assert_eq!(statuses, [expected, RaxStatus::Arch]);

    statuses.fill(RaxStatus::Arg);
    let status = rax_analyze_batch(
        items.as_ptr(),
        items.len(),
        2,
        analyses.as_mut_ptr().cast(),
        statuses.as_mut_ptr(),
    );
    assert_eq!(status, RaxStatus::Ok);
    assert_eq!(statuses, [expected, RaxStatus::Arch]);
}
