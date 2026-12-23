use rax_elf::{EM_HEXAGON, ElfClass};

use super::fixture::{self, Damage};
use super::parse;

#[test]
fn damaged_metadata_logs_one_warning_and_keeps_the_segments() {
    for class in [ElfClass::Elf32, ElfClass::Elf64] {
        let intact = fixture::image(class, EM_HEXAGON, 0x1000, None);
        let (elf, logged) = fixture::warnings(|| parse(&intact).unwrap());
        assert_eq!(elf.load_segments().count(), 1);
        assert!(logged.is_empty(), "{logged:?}");

        for damage in Damage::ALL {
            let image = fixture::image(class, EM_HEXAGON, 0x1000, Some(damage));
            let (elf, logged) = fixture::warnings(|| parse(&image).unwrap());
            assert_eq!(elf.program_headers()[0], intact_segment(&intact));
            assert_eq!(logged.len(), 1, "{class:?} {damage:?}: {logged:?}");
            assert!(logged[0].contains("ignoring damaged ELF metadata"));
            assert!(logged[0].contains("defects=1"), "{logged:?}");
        }
    }
}

fn intact_segment(image: &[u8]) -> rax_elf::ProgramHeader {
    parse(image).unwrap().program_headers()[0]
}

#[test]
fn a_warning_that_another_thread_logs_first_is_still_recorded() {
    let log = || tracing::warn!("same call site");
    let ((), logged) = fixture::warnings(|| {
        std::thread::spawn(log).join().unwrap();
        log();
    });
    assert_eq!(logged, ["message=same call site;"]);
}

#[test]
fn a_damaged_file_header_is_still_an_error() {
    let image = fixture::image(ElfClass::Elf64, EM_HEXAGON, 0x1000, None);
    for length in [4, 15, 63, 0x40 + 56] {
        let error = parse(&image[..length]).unwrap_err().to_string();
        assert!(error.contains("ELF parse error"), "{length}: {error}");
    }
}
