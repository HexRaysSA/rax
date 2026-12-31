//! Debug-object classes of a process without a debugger. The expected results
//! are those of the Wine conformance test `wine-info.c`; there is no native
//! capture to replay.

use super::*;
use crate::nt::status::{STATUS_ACCESS_VIOLATION, STATUS_PORT_NOT_SET};

/// Class, record length, status and record of an undebugged process.
const CLASSES: [(u32, u32, u32, u64); 2] = [(30, 8, STATUS_PORT_NOT_SET, 0), (31, 4, 0, 1)];

#[test]
fn undebugged_process_has_no_debug_object_and_inherits_no_debugger() {
    for arch in [WinArch::X64, WinArch::Arm64] {
        for (class, length, status, value) in CLASSES {
            for returned in [0, 64] {
                let (mut process, mut t, scratch) = setup(arch);
                let p = process.state_mut();
                let at = if returned == 0 { 0 } else { scratch + returned };
                arguments(p, &mut t, arch.ptr(u64::MAX), class, scratch, length, at);
                assert_eq!(dispatch(p, &mut t), Outcome::Continue);
                assert_eq!(t.cpu.gpr(0) as u32, status, "{arch} {class}");
                let mut expected = [0xA5; 128];
                let record = length as usize;
                expected[..record].copy_from_slice(&value.to_le_bytes()[..record]);
                if returned != 0 {
                    expected[64..68].copy_from_slice(&length.to_le_bytes());
                }
                assert_eq!(p.space.bytes(scratch, 128).unwrap(), expected);
            }
        }
    }
}

#[test]
fn debug_object_classes_reject_bad_length_handle_and_output() {
    for arch in [WinArch::X64, WinArch::Arm64] {
        for (class, length, _, _) in CLASSES {
            let current = arch.ptr(u64::MAX);
            for (handle, size, high, status) in [
                (current, 0, false, STATUS_INFO_LENGTH_MISMATCH),
                (current, length - 1, false, STATUS_INFO_LENGTH_MISMATCH),
                (current, length + 1, false, STATUS_INFO_LENGTH_MISMATCH),
                (0, length, false, STATUS_INVALID_HANDLE),
                (current, length, true, STATUS_ACCESS_VIOLATION),
            ] {
                let (mut process, mut t, scratch) = setup(arch);
                let p = process.state_mut();
                let output = if high { p.vm.high() } else { scratch };
                arguments(p, &mut t, handle, class, output, size, scratch + 64);
                assert_eq!(dispatch(p, &mut t), Outcome::Continue);
                assert_eq!(t.cpu.gpr(0) as u32, status, "{arch} {class} {size}");
                assert_eq!(p.space.bytes(scratch, 128).unwrap(), [0xA5; 128]);
            }
        }
    }
}
