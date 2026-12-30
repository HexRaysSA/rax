//! Recordings of Darwin programs (`rax-user --record`).
//!
//! The programs are static Mach-O images that this module builds, so the tests
//! need neither an SDK nor a macOS host.

use std::path::{Path, PathBuf};

use rax::user::image::macho::*;
use rax_record::system::{Cause, End, Return};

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

/// Writes the program `name` for `arch` that consists of `code`.
fn program(name: &str, arch: &str, code: &[u8]) -> PathBuf {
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
    let path = build_dir().join(format!("{name}-{arch}"));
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
    let history = files.history(arch);
    let names: Vec<_> = history.calls.iter().map(|(call, _)| &*call.name).collect();
    // The lane of the child does not have the call that made it.
    assert_eq!(names, ["fork", "wait4", "exit", "exit"], "{arch}");
    let ends: Vec<_> = history.processes.values().collect();
    assert_eq!(ends, [&End::Exited(37); 2], "{arch}");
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
    check("x86_64", &program("fork", "x86_64", &code.concat()));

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
    check("arm64", &program("fork", "arm64", &code));
}

/// The program sends itself a signal, whose handler returns at once.
fn check_calls(arch: &str, program: &Path) {
    let files = Files::new();
    let (run, stderr) = emulated_with(program, arch, &files.options());
    assert_eq!(run.status, Some(37), "{arch}: {stderr}");
    assert_eq!(files.compare(arch), 1, "{arch}");
    let history = files.history(arch);
    let calls = history.calls.iter().map(|(call, _)| {
        let number = call.number.unwrap() as i64;
        (number, &*call.name, call.arguments.len())
    });
    let expected = [
        (-28, "task_self_trap", 0),
        (46, "sigaction", 3),
        (20, "getpid", 0),
        (37, "kill", 3),
        (184, "sigreturn", 3),
        (1, "exit", 1),
    ];
    assert!(calls.eq(expected), "{arch}: {:#x?}", history.calls);
    let results: Vec<_> = history.calls.iter().map(|(_, result)| *result).collect();
    let has_succeeded = |result: &Option<Return>| result.map(|result| !result.has_failed);
    let results: Vec<_> = results.iter().map(has_succeeded).collect();
    // The last two do not return.
    let expected = [Some(true), Some(true), Some(true), Some(true), None, None];
    assert_eq!(results, expected, "{arch}");
    let (&process, &end) = history.processes.first_key_value().unwrap();
    assert_eq!(end, End::Exited(37), "{arch}");
    let (_, pid) = &history.calls[2];
    assert_eq!(pid.unwrap().value, process, "{arch}");
    let [signal] = &*history.exceptions else {
        panic!("{arch}: {:?}", history.exceptions);
    };
    assert_eq!(signal.cause, Cause::Signal, "{arch}");
    assert_eq!((signal.number, &*signal.name), (30, "SIGUSR1"), "{arch}");
    assert_eq!(signal.address, None, "{arch}");
    assert_eq!(history.resumed, 1, "{arch}");
}

#[test]
fn a_recording_has_the_calls_and_signals_of_a_program() {
    // Both begin with a `struct __sigaction` on the stack.
    let code = [
        &[0x48, 0x8d, 0x05, 0x42, 0, 0, 0][..], // lea rax, [rip + trampoline]
        &[0x6a, 0],                             // push 0
        &[0x50, 0x50],                          // push rax, twice
        &[0xb8, 28, 0, 0, 1],                   // mov eax, task_self_trap
        &[0x0f, 0x05],                          // syscall
        &[0xbf, 30, 0, 0, 0],                   // mov edi, SIGUSR1
        &[0x48, 0x89, 0xe6],                    // mov rsi, rsp
        &[0x31, 0xd2],                          // xor edx, edx
        &[0xb8, 46, 0, 0, 2],                   // mov eax, sigaction
        &[0x0f, 0x05],                          // syscall
        &[0xb8, 20, 0, 0, 2],                   // mov eax, getpid
        &[0x0f, 0x05],                          // syscall
        &[0x89, 0xc7],                          // mov edi, eax
        &[0xbe, 30, 0, 0, 0],                   // mov esi, SIGUSR1
        &[0xba, 1, 0, 0, 0],                    // mov edx, 1
        &[0xb8, 37, 0, 0, 2],                   // mov eax, kill
        &[0x0f, 0x05],                          // syscall
        &[0xbf, 37, 0, 0, 0],                   // mov edi, 37
        &[0xb8, 1, 0, 0, 2],                    // mov eax, exit
        &[0x0f, 0x05],                          // syscall
        &[0x4c, 0x89, 0xc7],                    // trampoline: mov rdi, r8
        &[0x4c, 0x89, 0xca],                    // mov rdx, r9
        &[0xb8, 184, 0, 0, 2],                  // mov eax, sigreturn
        &[0x0f, 0x05],                          // syscall
    ];
    check_calls("x86_64", &program("signal", "x86_64", &code.concat()));

    let code: [u32; 23] = [
        0x1000_0269, // adr x9, trampoline
        0xa9be_27e9, // stp x9, x9, [sp, #-32]!
        0xf900_0bff, // str xzr, [sp, #16]
        0x9280_0370, // mov x16, #-28, which is task_self_trap
        0xd400_1001, // svc #0x80
        0xd280_03c0, // mov x0, #30, which is SIGUSR1
        0x9100_03e1, // mov x1, sp
        0xd280_0002, // mov x2, #0
        0xd280_05d0, // mov x16, #46, which is sigaction
        0xd400_1001, // svc #0x80
        0xd280_0290, // mov x16, #20, which is getpid
        0xd400_1001, // svc #0x80
        0xd280_03c1, // mov x1, #30
        0xd280_0022, // mov x2, #1
        0xd280_04b0, // mov x16, #37, which is kill
        0xd400_1001, // svc #0x80
        0xd280_04a0, // mov x0, #37
        0xd280_0030, // mov x16, #1, which is exit
        0xd400_1001, // svc #0x80
        0xaa04_03e0, // trampoline: mov x0, x4
        0xaa05_03e2, // mov x2, x5
        0xd280_1710, // mov x16, #184, which is sigreturn
        0xd400_1001, // svc #0x80
    ];
    let code: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
    check_calls("arm64", &program("signal", "arm64", &code));
}
