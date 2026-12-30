//! Recordings of Darwin programs (`rax-user --record`).
//!
//! The programs are static Mach-O images that this module builds, so the tests
//! need neither an SDK nor a macOS host.

use std::path::{Path, PathBuf};

use rax::user::image::macho::*;

use super::recorded::Files;
use super::support::{build_dir, emulated_with};

const TEXT: u64 = 0x1_0000_0000;
const PAGE: u64 = 0x4000;
const ENTRY: u64 = 0x1000;

fn command(kind: u32, body: &[u8]) -> Vec<u8> {
    let size = 8 + body.len() as u32;
    [&kind.to_le_bytes(), &size.to_le_bytes(), body].concat()
}

fn segment(name: &[u8], address: u64, size: u64, file_size: u64, protection: u32) -> Vec<u8> {
    let mut body = name.to_vec();
    body.resize(16, 0);
    for value in [address, size, 0, file_size] {
        body.extend(value.to_le_bytes());
    }
    for value in [protection, protection, 0, 0] {
        body.extend(value.to_le_bytes());
    }
    command(LC_SEGMENT_64, &body)
}

/// Writes a program for `arch` that consists of `code`.
fn program(arch: &str, code: &[u8]) -> PathBuf {
    let (kind, subtype, flavor, count, pc) = match arch {
        "x86_64" => (
            CPU_TYPE_X86_64,
            CPU_SUBTYPE_X86_64_ALL,
            X86_THREAD_STATE64,
            X86_THREAD_STATE64_COUNT,
            16,
        ),
        _ => (
            CPU_TYPE_ARM64,
            CPU_SUBTYPE_ARM64_ALL,
            ARM_THREAD_STATE64,
            ARM_THREAD_STATE64_COUNT,
            32,
        ),
    };
    let mut thread = [flavor.to_le_bytes(), count.to_le_bytes()].concat();
    thread.resize(8 + count as usize * 4, 0);
    thread[8 + pc * 8..16 + pc * 8].copy_from_slice(&(TEXT + ENTRY).to_le_bytes());
    let commands = [
        segment(b"__PAGEZERO", 0, TEXT, 0, 0),
        segment(b"__TEXT", TEXT, PAGE, PAGE, VM_PROT_READ | VM_PROT_EXECUTE),
        command(LC_UNIXTHREAD, &thread),
    ];
    let count = commands.len() as u32;
    let commands = commands.concat();
    let size = commands.len() as u32;
    let header = [MH_MAGIC_64, kind, subtype, MH_EXECUTE, count, size, 0, 0];
    let mut image: Vec<u8> = header.iter().flat_map(|word| word.to_le_bytes()).collect();
    image.extend(commands);
    image.resize(ENTRY as usize, 0);
    image.extend(code);
    image.resize(PAGE as usize, 0);
    let path = build_dir().join(format!("recording-{arch}"));
    std::fs::write(&path, image).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

fn check(arch: &str, program: &Path) {
    let files = Files::new();
    let (run, stderr) = emulated_with(program, arch, &files.options());
    assert_eq!(run.status, Some(37), "{arch}: {stderr}");
    assert_eq!(files.compare(arch), 2, "{arch}");
    let places = files.places(arch);
    let program = program.to_str().unwrap();
    assert!(places.iter().eq([program]), "{arch}: {places:?}");
}

/// The programs fork. The parent waits for the child, and both exit with 37.
#[test]
fn a_recording_has_both_processes_of_a_program() {
    let code = [
        &[0xb8, 2, 0, 0, 2][..],                     // mov eax, fork
        &[0x0f, 0x05],                               // syscall
        &[0x85, 0xd2],                               // test edx, edx
        &[0x75, 0x15],                               // jnz exit
        &[0x48, 0xc7, 0xc7, 0xff, 0xff, 0xff, 0xff], // mov rdi, -1
        &[0x31, 0xf6],                               // xor esi, esi
        &[0x31, 0xd2],                               // xor edx, edx
        &[0x45, 0x31, 0xd2],                         // xor r10d, r10d
        &[0xb8, 7, 0, 0, 2],                         // mov eax, wait4
        &[0x0f, 0x05],                               // syscall
        &[0xbf, 37, 0, 0, 0],                        // exit: mov edi, 37
        &[0xb8, 1, 0, 0, 2],                         // mov eax, exit
        &[0x0f, 0x05],                               // syscall
    ];
    check("x86_64", &program("x86_64", &code.concat()));

    let code: [u32; 12] = [
        0xd280_0050, // mov x16, #2, which is fork
        0xd400_1001, // svc #0x80
        0xb500_00e1, // cbnz x1, exit
        0x9280_0000, // mov x0, #-1
        0xd280_0001, // mov x1, #0
        0xd280_0002, // mov x2, #0
        0xd280_0003, // mov x3, #0
        0xd280_00f0, // mov x16, #7, which is wait4
        0xd400_1001, // svc #0x80
        0xd280_04a0, // exit: mov x0, #37
        0xd280_0030, // mov x16, #1
        0xd400_1001, // svc #0x80
    ];
    let code: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
    check("arm64", &program("arm64", &code));
}
