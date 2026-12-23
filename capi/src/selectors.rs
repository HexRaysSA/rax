//! Exported entry points accept the selected guests and reject the others.

use std::mem::MaybeUninit;
use std::ptr;

use crate::arch::{RAX_BACKEND_DEFAULT, RAX_MODE_16, RAX_MODE_32};
use crate::decode::rax_decode;
use crate::engine::{
    PAGE, RaxEngineConfig, rax_engine_close, rax_engine_open, rax_engine_open_config,
};
use crate::mem::RAX_PROT_ALL;
use crate::oracle_batch::{RaxBatchItem, rax_analyze_batch, rax_decode_batch};
use crate::reg::rax_reg_size;
use crate::smir::{RaxSmirInstruction, rax_smir_lift_arm, rax_smir_lift_x64};
use crate::vm::{RAX_THREADING_AUTO, RaxVmConfig, rax_vm_close, rax_vm_open};
use crate::{RaxAnalysis, RaxArch, RaxDecoded, RaxStatus, rax_process_open_image};

/// Every C architecture with whether this build includes its guest.
fn guests() -> [(RaxArch, bool); 6] {
    let arm = cfg!(feature = "guest-arm");
    [
        (RaxArch::X86, cfg!(feature = "guest-x86_64")),
        (RaxArch::Arm, arm),
        (RaxArch::Arm64, arm),
        (RaxArch::CortexM, arm),
        (RaxArch::Riscv64, cfg!(feature = "guest-riscv")),
        (RaxArch::Hexagon, cfg!(feature = "guest-hexagon")),
    ]
}

#[test]
fn guest_selection_applies_to_execution_and_decode() {
    for (arch, enabled) in guests() {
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

/// Opens and closes an engine with the given memory and extension fields.
fn open_engine(arch: RaxArch, mem_base: u64, mem_size: u64, riscv_ext: u64) -> RaxStatus {
    let config = RaxEngineConfig {
        size: size_of::<RaxEngineConfig>() as u32,
        arch: arch as i32,
        mode: 0,
        backend: RAX_BACKEND_DEFAULT,
        mem_base,
        mem_size,
        mem_perms: RAX_PROT_ALL,
        flags: 0,
        riscv_ext,
    };
    let mut engine = ptr::null_mut();
    let status = rax_engine_open_config(&config, &mut engine);
    assert_eq!(!engine.is_null(), status == RaxStatus::Ok, "{arch:?}");
    rax_engine_close(engine);
    status
}

/// Opens and closes a VM with the given memory and extension fields.
fn open_vm(arch: RaxArch, mem_base: u64, mem_size: u64, riscv_ext: u64) -> RaxStatus {
    let config = RaxVmConfig {
        size: size_of::<RaxVmConfig>() as u32,
        arch: arch as i32,
        mode: 0,
        vcpu_count: 1,
        mem_base,
        mem_size,
        mem_perms: RAX_PROT_ALL,
        flags: 0,
        threading_mode: RAX_THREADING_AUTO,
        _reserved: 0,
        riscv_ext,
    };
    let mut vm = ptr::null_mut();
    let status = rax_vm_open(&config, &mut vm);
    assert_eq!(!vm.is_null(), status == RaxStatus::Ok, "{arch:?}");
    rax_vm_close(vm);
    status
}

#[test]
fn argument_errors_precede_guest_selection() {
    let last_page = u64::MAX - (PAGE - 1);
    // Undefined for RISC-V and nonzero for every other architecture.
    let bad_ext = 1u64 << 63;

    for (arch, enabled) in guests() {
        let valid = if enabled {
            RaxStatus::Ok
        } else {
            RaxStatus::Unsupported
        };
        // A zero size selects the default RAM size.
        for (mem_base, mem_size, riscv_ext, expected) in [
            (0, 0, 0, valid),
            (0, PAGE + 1, 0, RaxStatus::Arg),
            (1, PAGE, 0, RaxStatus::Arg),
            (last_page, PAGE, 0, RaxStatus::Bounds),
            (0, 0, bad_ext, RaxStatus::Arg),
        ] {
            let case = format!("{arch:?} base={mem_base:#x} size={mem_size:#x} ext={riscv_ext:#x}");
            let status = open_engine(arch, mem_base, mem_size, riscv_ext);
            assert_eq!(status, expected, "engine {case}");
            let status = open_vm(arch, mem_base, mem_size, riscv_ext);
            assert_eq!(status, expected, "vm {case}");
        }
    }
}

#[test]
fn register_widths_do_not_depend_on_guest_selection() {
    for (arch, id, width) in [
        (RaxArch::X86, 0x0100, 8),       // RAX
        (RaxArch::X86, 0x0200, 4),       // EAX
        (RaxArch::Arm, 0x0100, 4),       // R0
        (RaxArch::Arm, 0x0400, 16),      // Q0
        (RaxArch::Arm64, 0x0100, 8),     // X0
        (RaxArch::Arm64, 0x0200, 16),    // V0
        (RaxArch::CortexM, 0x0100, 4),   // R0
        (RaxArch::Riscv64, 0x0100, 8),   // x0
        (RaxArch::Riscv64, 0x0300, 16),  // v0
        (RaxArch::Hexagon, 0x0100, 4),   // R0
        (RaxArch::Hexagon, 0x0200, 128), // V0
    ] {
        assert_eq!(rax_reg_size(arch as i32, id), width, "{arch:?} {id:#x}");
    }

    for (arch, _) in guests() {
        assert_eq!(rax_reg_size(arch as i32, 0x7fff), 0, "{arch:?}");
    }
    assert_eq!(rax_reg_size(-1, 0x0100), 0);
}

#[test]
fn only_selected_personalities_reach_the_image_loader() {
    use rax_user_core::image::macho::MH_EXECUTE;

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

    // Analysis validates the mode before the guest selection.
    let invalid_mode = RaxBatchItem {
        mode: RAX_MODE_16 | RAX_MODE_32,
        ..request(RaxArch::X86 as i32)
    };
    let mut item_status = RaxStatus::Ok;
    let status = rax_analyze_batch(
        &invalid_mode,
        1,
        1,
        analyses.as_mut_ptr().cast(),
        &mut item_status,
    );
    assert_eq!(status, RaxStatus::Ok);
    assert_eq!(item_status, RaxStatus::Mode);
}
