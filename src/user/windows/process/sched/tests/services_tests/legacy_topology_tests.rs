//! Windows build 29708 class 73, including its WoW64 conversion path.

use super::*;
use crate::user::windows::nt::status::STATUS_INVALID_INFO_CLASS;

const CLASS: u64 = 73;
const SENTINEL: u32 = 0xA5A5_A5A5;

fn status(p: &mut Proc, t: &mut Thread, args: [u64; 6]) -> u32 {
    assert_eq!(group_call(p, t, args), Outcome::Continue);
    t.cpu.gpr(0) as u32
}

fn expected_records(arch: WinArch) -> (Vec<u8>, usize) {
    let (stride, relationship) = if arch == WinArch::X86 {
        (24, 4)
    } else {
        (32, 8)
    };
    let mut bytes = vec![0; 3 * stride];
    for (record, relation) in bytes.chunks_mut(stride).zip([3u32, 0, 1]) {
        record[0] = 1;
        record[relationship..relationship + 4].copy_from_slice(&relation.to_le_bytes());
    }
    (bytes, stride)
}

#[test]
fn legacy_topology_extended_lengths_emit_only_complete_records() {
    for arch in WinArch::ALL {
        let (mut process, mut t, input) = group_fixture(arch);
        let p = process.state_mut();
        let output = input + PAGE_SIZE;
        let returned = input + 2 * PAGE_SIZE;
        let (records, stride) = expected_records(arch);
        let required = records.len();
        p.space.w64(input, 0).unwrap();
        for length in [
            0,
            1,
            stride,
            stride + 1,
            required - 1,
            required,
            required + 7,
        ] {
            let mut expected = vec![0xA5; 128];
            p.space.wr(output, &expected).unwrap();
            p.space.w32(returned, SENTINEL).unwrap();
            let short = length < required;
            assert_eq!(
                status(
                    p,
                    &mut t,
                    [CLASS, input + 2, 3, output, length as u64, returned]
                ),
                if short {
                    STATUS_INFO_LENGTH_MISMATCH
                } else {
                    STATUS_SUCCESS
                },
                "{arch}/{length}"
            );
            let written = if short && arch == WinArch::X86 {
                0
            } else {
                (length.min(required) / stride) * stride
            };
            expected[..written].copy_from_slice(&records[..written]);
            assert_eq!(p.space.bytes(output, expected.len()).unwrap(), expected);
            assert_eq!(p.space.u32(returned).unwrap(), required as u32);
        }
        assert_eq!(
            status(p, &mut t, [CLASS, input, u32::MAX.into(), output, 0, 0]),
            STATUS_INFO_LENGTH_MISMATCH
        );
    }
}

#[test]
fn legacy_topology_extended_probe_order_differs_on_wow64() {
    for arch in WinArch::ALL {
        let (mut process, mut t, input) = group_fixture(arch);
        let p = process.state_mut();
        let output = input + PAGE_SIZE;
        let returned = input + 2 * PAGE_SIZE;
        let (records, _) = expected_records(arch);
        let size = records.len() as u64;
        let wow = arch == WinArch::X86;
        for (source, length, target, retlen, group, native, converted) in [
            (
                0,
                2,
                0,
                0,
                0,
                STATUS_INVALID_PARAMETER,
                STATUS_INVALID_PARAMETER,
            ),
            (
                input,
                0,
                0,
                0,
                0,
                STATUS_INVALID_PARAMETER,
                STATUS_INVALID_PARAMETER,
            ),
            (
                input,
                1,
                0,
                0,
                0,
                STATUS_ACCESS_VIOLATION,
                STATUS_ACCESS_VIOLATION,
            ),
            (
                input + 1,
                2,
                0,
                0,
                0,
                STATUS_DATATYPE_MISALIGNMENT,
                STATUS_DATATYPE_MISALIGNMENT,
            ),
            (
                input,
                1,
                output + 1,
                returned,
                0,
                STATUS_DATATYPE_MISALIGNMENT,
                STATUS_INVALID_PARAMETER,
            ),
            (
                4,
                2,
                output + 1,
                returned,
                0,
                STATUS_DATATYPE_MISALIGNMENT,
                STATUS_ACCESS_VIOLATION,
            ),
            (
                input,
                2,
                4,
                returned,
                1,
                STATUS_ACCESS_VIOLATION,
                STATUS_INVALID_PARAMETER,
            ),
            (
                input,
                2,
                output,
                4,
                1,
                STATUS_ACCESS_VIOLATION,
                STATUS_INVALID_PARAMETER,
            ),
        ] {
            p.space.w16(input, group).unwrap();
            p.space.w32(returned, SENTINEL).unwrap();
            let result = status(p, &mut t, [CLASS, source, length, target, size, retlen]);
            assert_eq!(
                result,
                if wow { converted } else { native },
                "{arch}/{source:#x}/{length}/{target:#x}/{retlen:#x}"
            );
            assert_eq!(p.space.u32(returned).unwrap(), SENTINEL);
        }

        p.space.w16(input, 0).unwrap();
        p.space.wr(output, &[0xA5; 128]).unwrap();
        assert_eq!(
            status(p, &mut t, [CLASS, input, 2, output, size, 4]),
            STATUS_ACCESS_VIOLATION
        );
        assert_eq!(
            p.space.bytes(output, records.len()).unwrap(),
            if wow {
                records.clone()
            } else {
                vec![0xA5; records.len()]
            }
        );
    }
}

#[test]
fn legacy_topology_extended_preserves_alias_order_and_unused_bytes() {
    for arch in WinArch::ALL {
        let (mut process, mut t, input) = group_fixture(arch);
        let p = process.state_mut();
        let output = input + PAGE_SIZE;
        let (mut records, _) = expected_records(arch);
        let size = records.len() as u64;
        p.space.w16(output, 0).unwrap();
        assert_eq!(
            status(p, &mut t, [CLASS, output, 2, output, size, output + 17]),
            STATUS_SUCCESS
        );
        records[17..21].copy_from_slice(&(size as u32).to_le_bytes());
        assert_eq!(p.space.bytes(output, records.len()).unwrap(), records);
        assert_eq!(p.space.u8(output + size).unwrap(), 0xA5);

        p.space.w16(input, 0).unwrap();
        let expected = if arch == WinArch::X86 {
            STATUS_SUCCESS
        } else {
            STATUS_DATATYPE_MISALIGNMENT
        };
        assert_eq!(
            status(p, &mut t, [CLASS, input, 2, output + 1, size, input]),
            expected
        );
        assert_eq!(
            p.space.u16(input).unwrap(),
            if arch == WinArch::X86 { size as u16 } else { 0 }
        );
    }
}

#[test]
fn legacy_topology_probe_and_conversion_preserve_guard_side_effects() {
    for arch in WinArch::ALL {
        let (mut process, mut t, input) = group_fixture(arch);
        let p = process.state_mut();
        let guard = input + 2 * PAGE_SIZE;
        let returned = guard + PAGE_SIZE;
        let (records, _) = expected_records(arch);
        p.space.w64(input, 0).unwrap();
        for (accessible, wow_written) in [(0, 0), (4, 4), (20, 4), (24, 24), (32, 28), (64, 52)] {
            let output = guard - accessible;
            p.space.wr(output, &[0xA5; 128]).unwrap();
            p.space.w32(returned, SENTINEL).unwrap();
            p.vm.protect(guard, PAGE_SIZE, prot::READWRITE | prot::GUARD)
                .unwrap();
            assert_eq!(
                status(
                    p,
                    &mut t,
                    [CLASS, input, 2, output, records.len() as u64, returned]
                ),
                STATUS_GUARD_PAGE_VIOLATION
            );
            let written = if arch == WinArch::X86 { wow_written } else { 0 };
            let mut expected = [0xA5; 128];
            expected[..written].copy_from_slice(&records[..written]);
            assert_eq!(p.space.bytes(output, 128).unwrap(), expected);
            assert_eq!(p.space.u32(returned).unwrap(), SENTINEL);
            assert_eq!(p.vm.query(guard).unwrap().protect, prot::READWRITE);
        }

        p.vm.protect(input, PAGE_SIZE, prot::READWRITE | prot::GUARD)
            .unwrap();
        assert_eq!(
            status(
                p,
                &mut t,
                [CLASS, input, 2, 0, records.len() as u64, returned]
            ),
            STATUS_ACCESS_VIOLATION
        );
        assert_eq!(
            p.vm.query(input).unwrap().protect,
            prot::READWRITE | prot::GUARD
        );
    }
}

#[test]
fn legacy_topology_ordinary_accepts_native_abis_only() {
    for arch in WinArch::ALL {
        let (mut process, mut t, output) = topology_fixture(arch, "NtQuerySystemInformation");
        let p = process.state_mut();
        let returned = output + PAGE_SIZE;
        let (records, stride) = expected_records(arch);
        let size = records.len();
        for (target, length) in [(output, size), (output, size - 1), (output + 1, size)] {
            let mut expected = vec![0xA5; 128];
            p.space.wr(output, &expected).unwrap();
            p.space.w32(returned, SENTINEL).unwrap();
            let (expected_status, written, reported) = if arch == WinArch::X86 {
                (STATUS_INVALID_INFO_CLASS, 0, SENTINEL)
            } else if target != output {
                (STATUS_DATATYPE_MISALIGNMENT, 0, SENTINEL)
            } else if length < size {
                (STATUS_INFO_LENGTH_MISMATCH, size - stride, size as u32)
            } else {
                (STATUS_SUCCESS, size, size as u32)
            };
            assert_eq!(
                status(p, &mut t, [CLASS, target, length as u64, returned, 0, 0]),
                expected_status
            );
            expected[..written].copy_from_slice(&records[..written]);
            assert_eq!(p.space.bytes(output, 128).unwrap(), expected);
            assert_eq!(p.space.u32(returned).unwrap(), reported);
        }
    }
}
