//! Guest memory after a kernel load through the machine interface, checked
//! against literal addresses and boot protocol offsets.
use std::path::Path;

use super::*;
use crate::config::{ArchKind, BackendKind, CliConfig, MemorySize};
use crate::machine::x86_64::pc::bootparam::tests::{TempImage, bzimage, pattern};

const RAM: usize = 64 << 20;
/// First address of the four pages below the end of RAM that RAX reserves.
const RESERVED: u64 = 0x3ff_c000;
const COMMAND_LINE: &str = "console=ttyS0 quiet";

struct Boot {
    result: Result<BootInfo>,
    mem: GuestMemoryMmap,
}

impl Boot {
    fn new(kernel: &[u8], initrd: Option<&[u8]>, cmdline: &str) -> Self {
        let kernel = TempImage::new(kernel);
        let initrd = initrd.map(TempImage::new);
        Self::from_files(
            kernel.path(),
            initrd.as_ref().map(|file| file.path()),
            cmdline,
        )
    }

    fn from_files(kernel: &Path, initrd: Option<&Path>, cmdline: &str) -> Self {
        let mut config = VmConfig::from_sources(
            CliConfig {
                arch: Some(ArchKind::X86_64),
                backend: Some(BackendKind::Emulator),
                kernel: Some(kernel.to_path_buf()),
                initrd: initrd.map(Path::to_path_buf),
                cmdline: Some(cmdline.to_string()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        config.memory = MemorySize(RAM as u64);

        let mem = GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), RAM)]).unwrap();
        // Stale contents below 1 MiB, around the load address and at the top.
        for (address, len) in [
            (0, 0x10_0000),
            (0x100_0000, 0x10_0000),
            (0x3f0_0000, 0x10_0000),
        ] {
            mem.write_slice(&vec![0xff; len], GuestAddress(address))
                .unwrap();
        }
        Self {
            result: PcMachine::new().load_kernel(&mem, &config),
            mem,
        }
    }

    fn read(&self, address: u64, len: usize) -> Vec<u8> {
        let mut bytes = vec![0; len];
        self.mem
            .read_slice(&mut bytes, GuestAddress(address))
            .unwrap();
        bytes
    }

    fn entry(&self) -> u64 {
        let boot = self.result.as_ref().unwrap().as_x86_64().unwrap();
        assert_eq!(boot.boot_params_addr, GuestAddress(0x7000));
        assert!(boot.real_mode.is_none());
        boot.entry_point
    }

    fn error(&self) -> &str {
        match &self.result {
            Ok(_) => panic!("expected a kernel load error"),
            Err(Error::KernelLoad(text)) => text,
            Err(other) => panic!("expected a kernel load error, got {other}"),
        }
    }

    /// The kind and text of the error for a file that cannot be read.
    fn io_error(&self) -> (io::ErrorKind, String) {
        match &self.result {
            Ok(_) => panic!("expected an I/O error"),
            Err(Error::Io(error)) => (error.kind(), error.to_string()),
            Err(other) => panic!("expected an I/O error, got {other}"),
        }
    }
}

/// The parts of the zero page that do not depend on the kernel format: a VGA
/// text console, the loader fields, the command line and 64 MiB of RAM.
fn expected_zero_page(header: &[u8], initrd: Option<(u32, u32)>) -> Vec<u8> {
    let mut page = vec![0; 0x1000];
    page[0x06] = 3;
    page[0x07] = 80;
    page[0x0e] = 25;
    page[0x0f] = 1;
    page[0x10] = 16;
    page[0x1f1..0x1f1 + header.len()].copy_from_slice(header);
    page[0x210] = 0xff;
    page[0x211] |= 0x41;
    page[0x228..0x22c].copy_from_slice(&0x2_0000u32.to_le_bytes());
    page[0x238..0x23c].copy_from_slice(&(COMMAND_LINE.len() as u32 + 1).to_le_bytes());
    if let Some((address, size)) = initrd {
        page[0x218..0x21c].copy_from_slice(&address.to_le_bytes());
        page[0x21c..0x220].copy_from_slice(&size.to_le_bytes());
    }

    let map: [(u64, u64, u32); 4] = [
        (0, 0x9_fc00, 1),
        (0x9_fc00, 0x6_0400, 2),
        (0x10_0000, RESERVED - 0x10_0000, 1),
        (RESERVED, 0x4000, 2),
    ];
    page[0x1e8] = map.len() as u8;
    for (index, (address, size, kind)) in map.into_iter().enumerate() {
        let at = 0x2d0 + index * 20;
        page[at..at + 8].copy_from_slice(&address.to_le_bytes());
        page[at + 8..at + 16].copy_from_slice(&size.to_le_bytes());
        page[at + 16..at + 20].copy_from_slice(&kind.to_le_bytes());
    }
    page
}

/// An x86-64 executable with one segment at 16 MiB: 3000 file bytes, then BSS
/// up to 0x3000 bytes.
fn elf_kernel() -> Vec<u8> {
    let mut image = vec![0; 0x1000];
    image[..7].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1]);
    image[16..18].copy_from_slice(&2u16.to_le_bytes());
    image[18..20].copy_from_slice(&62u16.to_le_bytes());
    image[20..24].copy_from_slice(&1u32.to_le_bytes());
    image[24..32].copy_from_slice(&0x100_0010u64.to_le_bytes());
    image[32..40].copy_from_slice(&64u64.to_le_bytes());
    image[52..54].copy_from_slice(&64u16.to_le_bytes());
    image[54..56].copy_from_slice(&56u16.to_le_bytes());
    image[56..58].copy_from_slice(&1u16.to_le_bytes());
    image[64..68].copy_from_slice(&1u32.to_le_bytes());
    image[68..72].copy_from_slice(&7u32.to_le_bytes());
    for (field, value) in [
        (8, 0x1000u64),
        (16, 0x100_0000),
        (24, 0x100_0000),
        (32, 3000),
        (40, 0x3000),
        (48, 0x1000),
    ] {
        image[64 + field..72 + field].copy_from_slice(&value.to_le_bytes());
    }
    image.extend_from_slice(&pattern(3000));
    image
}

fn assert_elf_loaded(boot: &Boot) {
    assert_eq!(boot.entry(), 0x100_0010);
    assert_eq!(boot.read(0x100_0000, 3000), pattern(3000));
    assert_eq!(
        boot.read(0x100_0000 + 3000, 0x3000 - 3000),
        vec![0; 0x3000 - 3000]
    );
    assert_eq!(boot.read(0x100_3000, 1), [0xff]);
}

#[test]
fn bzimage_boot_state_matches_the_protocol() {
    let kernel = pattern(300_001);
    let image = bzimage(27, &kernel);
    let initrd = pattern(5000);
    let boot = Boot::new(&image, Some(&initrd), COMMAND_LINE);

    assert_eq!(boot.entry(), 0x100_0200);
    assert!(boot.read(0x100_0000, kernel.len()) == kernel);
    assert_eq!(boot.read(0x100_0000 + 300_001, 1), [0xff]);
    assert_eq!(
        boot.read(0x2_0000, COMMAND_LINE.len() + 2),
        [COMMAND_LINE.as_bytes(), &[0, 0xff]].concat()
    );

    // The highest page-aligned address that ends below the reserved pages.
    let initrd_address = RESERVED as u32 - 0x2000;
    let mut header = image[0x1f1..0x26c].to_vec();
    header[0x214 - 0x1f1..0x218 - 0x1f1].copy_from_slice(&0x100_0000u32.to_le_bytes());
    header[0x258 - 0x1f1..0x260 - 0x1f1].copy_from_slice(&0x507_6000u64.to_le_bytes());
    assert_eq!(
        boot.read(0x7000, 0x1000),
        expected_zero_page(&header, Some((initrd_address, 5000)))
    );
    assert_eq!(boot.read(0x6fff, 1), [0xff]);
    assert_eq!(boot.read(0x8000, 1), [0xff]);
    assert_eq!(boot.read(u64::from(initrd_address), 5000), initrd);
}

#[test]
fn initrd_stays_below_the_limit_in_the_setup_header() {
    let initrd = pattern(100);
    for (limit, expected) in [
        (0u32, 0x3ff_b000u32),
        (0x27f_ffff, 0x27f_f000),
        (0x3f0_0062, 0x3ef_f000),
        (0x3f0_0063, 0x3f0_0000),
        (u32::MAX, 0x3ff_b000),
    ] {
        let mut image = bzimage(1, &pattern(0x1000));
        image[0x22c..0x230].copy_from_slice(&limit.to_le_bytes());
        let boot = Boot::new(&image, Some(&initrd), "");
        boot.entry();
        assert_eq!(
            boot.read(0x7218, 8),
            [expected.to_le_bytes(), 100u32.to_le_bytes()].concat(),
            "initrd_addr_max={limit:#x}"
        );
        assert_eq!(boot.read(u64::from(expected), 100), initrd);
    }

    let mut image = bzimage(1, &pattern(0x1000));
    image[0x22c..0x230].copy_from_slice(&0x100_0fffu32.to_le_bytes());
    let boot = Boot::new(&image, Some(&initrd), "");
    assert_eq!(boot.error(), "initrd overlaps kernel image");
    let boot = Boot::new(&bzimage(1, &[]), Some(&[]), "");
    assert_eq!(boot.error(), "initrd is empty");
}

#[test]
fn elf_boot_state_matches_the_protocol() {
    let initrd = pattern(5000);
    let boot = Boot::new(&elf_kernel(), Some(&initrd), COMMAND_LINE);
    assert_elf_loaded(&boot);

    // An ELF kernel has no setup header, so pref_address and the rest stay zero.
    let initrd_address = RESERVED as u32 - 0x2000;
    assert_eq!(
        boot.read(0x7000, 0x1000),
        expected_zero_page(&[0; 123], Some((initrd_address, 5000)))
    );
    assert_eq!(boot.read(u64::from(initrd_address), 5000), initrd);
}

#[test]
fn elf_kernel_with_damaged_section_headers_still_loads() {
    for (offset, entry_size, count, names) in [
        // The table lies outside the file.
        (0x7fff_0000u64, 64u16, 9u16, 8u16),
        (u64::MAX, 64, 9, 8),
        // The table is inside the file but its entries are not sections.
        (0x1000, 64, 4, 3),
        // Wrong entry size and an index past the end.
        (0x1000, 1, 2, 0xfff0),
    ] {
        let mut image = elf_kernel();
        image[40..48].copy_from_slice(&offset.to_le_bytes());
        image[58..60].copy_from_slice(&entry_size.to_le_bytes());
        image[60..62].copy_from_slice(&count.to_le_bytes());
        image[62..64].copy_from_slice(&names.to_le_bytes());
        assert_elf_loaded(&Boot::new(&image, None, COMMAND_LINE));
    }
}

#[test]
fn unusable_elf_kernels_are_rejected_before_any_write() {
    let mut truncated = elf_kernel();
    truncated.truncate(0x30);
    let mut bad_class = elf_kernel();
    bad_class[4] = 9;
    let mut headers_outside = elf_kernel();
    headers_outside[32..40].copy_from_slice(&0x10_0000u64.to_le_bytes());
    let mut no_segments = elf_kernel();
    no_segments[56..58].copy_from_slice(&0u16.to_le_bytes());
    let mut data_outside = elf_kernel();
    data_outside[72..80].copy_from_slice(&u64::MAX.to_le_bytes());
    for (image, expected) in [
        (truncated, "ELF parse error: "),
        (bad_class, "ELF parse error: invalid file class 9"),
        (headers_outside, "ELF parse error: 1 program headers"),
        (no_segments, "ELF kernel has no loadable memory"),
        (data_outside, "ELF file extent is outside its input"),
    ] {
        let boot = Boot::new(&image, None, COMMAND_LINE);
        assert!(boot.error().starts_with(expected), "{}", boot.error());
        assert_eq!(boot.read(0x100_0000, 16), [0xff; 16]);
        assert_eq!(boot.read(0x7000, 16), [0xff; 16]);
    }
}

#[test]
fn raw_image_gets_a_command_line_but_no_zero_page() {
    let kernel = pattern(9999);
    let boot = Boot::new(&kernel, Some(&[0x5a; 64]), COMMAND_LINE);
    assert_eq!(boot.entry(), 0x100_0000);
    assert_eq!(boot.read(0x100_0000, 9999), kernel);
    assert_eq!(boot.read(0x100_0000 + 9999, 1), [0xff]);
    assert_eq!(boot.read(0x7000, 0x1000), vec![0xff; 0x1000]);
    assert_eq!(boot.read(0x2_0000, 13), b"console=ttyS0");
    assert_eq!(boot.read(RESERVED - 0x1000, 64), [0x5a; 64]);

    let boot = Boot::new(&[], None, COMMAND_LINE);
    assert_eq!(boot.error(), "raw kernel is outside usable PC RAM");
}

#[test]
fn kernels_end_below_the_reserved_pages() {
    let room = (RESERVED - 0x100_0000) as usize;
    let kernel = pattern(room);

    let boot = Boot::new(&bzimage(1, &kernel[..room - 1]), None, "");
    assert_eq!(boot.entry(), 0x100_0200);
    assert!(boot.read(0x100_0000, room - 1) == kernel[..room - 1]);
    assert_eq!(boot.read(RESERVED - 1, 1), [0xff]);

    let boot = Boot::new(&bzimage(1, &kernel), None, "");
    assert_eq!(boot.error(), "kernel image overlaps reserved low RAM");
    assert_eq!(
        boot.read(0x100_0000, 16),
        [0xff; 16],
        "nothing may be written"
    );

    let boot = Boot::new(&kernel, None, "");
    assert_eq!(boot.error(), "raw kernel overlaps reserved low RAM");
    assert_eq!(
        boot.read(0x100_0000, 16),
        [0xff; 16],
        "nothing may be written"
    );
}

/// A file of 2^62 bytes, zero except for `contents` at `offset`, and its path.
///
/// Its file system lives in RAM, accepts that length and stores only the pages
/// that hold `contents`. The file has no directory entry, so it disappears with
/// its descriptor even when the process aborts.
#[cfg(target_os = "linux")]
fn enormous_file(offset: u64, contents: &[u8]) -> (std::fs::File, std::path::PathBuf) {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::FileExt;

    // SAFETY: the name is a NUL-terminated string with static lifetime, and
    // the call accesses no other memory of this process.
    let descriptor = unsafe { libc::memfd_create(c"rax-linux-boot".as_ptr(), libc::MFD_CLOEXEC) };
    assert!(
        descriptor >= 0,
        "memfd_create failed: {}",
        std::io::Error::last_os_error()
    );
    // SAFETY: the call above returned this open descriptor, which nothing else
    // owns or closes.
    let file = unsafe { std::fs::File::from_raw_fd(descriptor) };
    file.write_all_at(contents, offset).unwrap();
    file.set_len(1 << 62).unwrap();
    let path = format!("/proc/self/fd/{}", file.as_raw_fd()).into();
    (file, path)
}

/// No allocator can supply 2^62 bytes, whatever the overcommit policy.
#[cfg(target_os = "linux")]
#[test]
fn enormous_files_are_errors_for_every_image_format() {
    let bzimage_header = bzimage(1, &[]);
    for (contents, expected) in [
        (
            &bzimage_header[..],
            "kernel image overlaps reserved low RAM",
        ),
        (&[], "raw kernel overlaps reserved low RAM"),
    ] {
        let (_file, path) = enormous_file(0, contents);
        let boot = Boot::from_files(&path, None, COMMAND_LINE);
        assert_eq!(boot.error(), expected);
        assert_eq!(boot.read(0x100_0000, 16), [0xff; 16]);
        assert_eq!(boot.read(0x7000, 16), [0xff; 16]);
    }

    let (_file, elf) = enormous_file(0, &elf_kernel());
    let boot = Boot::from_files(&elf, None, COMMAND_LINE);
    let expected = format!("failed to read kernel {}: out of memory", elf.display());
    assert_eq!(boot.io_error(), (io::ErrorKind::OutOfMemory, expected));
    assert_eq!(boot.read(0x100_0000, 16), [0xff; 16]);
    assert_eq!(boot.read(0x7000, 16), [0xff; 16]);

    let (_file, iso) = enormous_file(0x8001, b"CD001");
    let boot = Boot::from_files(&iso, None, COMMAND_LINE);
    assert!(
        matches!(
            &boot.result,
            Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::OutOfMemory
        ),
        "{:?}",
        boot.result.err()
    );

    let kernel = TempImage::new(&bzimage_header);
    let (_file, initrd) = enormous_file(0, &[1]);
    let boot = Boot::from_files(kernel.path(), Some(&initrd), COMMAND_LINE);
    assert_eq!(boot.error(), "initrd does not fit in guest memory");
}

/// A directory exists, as configuration requires, and cannot be read.
#[cfg(unix)]
#[test]
fn unreadable_files_are_io_errors_that_name_the_file() {
    let directory = std::env::temp_dir();
    let expected = |what: &str| format!("failed to read {what} {}: ", directory.display());

    let boot = Boot::from_files(&directory, None, COMMAND_LINE);
    let (kind, text) = boot.io_error();
    assert_eq!(kind, io::ErrorKind::IsADirectory);
    assert!(text.starts_with(&expected("kernel")), "{text}");

    let kernel = TempImage::new(&bzimage(1, &[]));
    let boot = Boot::from_files(kernel.path(), Some(&directory), COMMAND_LINE);
    let (kind, text) = boot.io_error();
    assert_eq!(kind, io::ErrorKind::IsADirectory);
    assert!(text.starts_with(&expected("initrd")), "{text}");
}

#[test]
fn unusable_bzimages_and_command_lines_are_rejected() {
    let mut old = bzimage(1, &[]);
    old[0x206..0x208].copy_from_slice(&0x01ffu16.to_le_bytes());
    let mut low = bzimage(1, &[]);
    low[0x211] = 0;
    let mut short = bzimage(1, &[]);
    short.truncate(0x240);
    for (image, expected) in [
        (old, "bzImage boot protocol 0x01ff is older than 0x0200"),
        (
            low,
            "bzImage kernel must load below 1 MiB (LOADED_HIGH is clear)",
        ),
        (
            short,
            "bzImage has 576 bytes and ends inside its setup header",
        ),
    ] {
        let boot = Boot::new(&image, None, COMMAND_LINE);
        assert_eq!(boot.error(), expected);
        assert_eq!(boot.read(0x7000, 16), [0xff; 16]);
    }

    let longest = "x".repeat(4095);
    let boot = Boot::new(&bzimage(1, &[]), None, &longest);
    boot.entry();
    assert_eq!(boot.read(0x7238, 4), 4096u32.to_le_bytes());
    assert_eq!(
        boot.read(0x2_0000, 4097),
        [longest.as_bytes(), &[0, 0xff]].concat()
    );
    for (cmdline, expected) in [
        (
            "x".repeat(4096),
            "kernel command line has 4096 bytes, more than the limit of 4095",
        ),
        (
            "a\tb".into(),
            "kernel command line contains '\\t', which is not printable ASCII",
        ),
    ] {
        let boot = Boot::new(&bzimage(1, &[]), None, &cmdline);
        assert!(
            matches!(&boot.result, Err(Error::InvalidConfig(text)) if text == expected),
            "{:?}",
            boot.result.err()
        );
        assert_eq!(boot.read(0x2_0000, 16), [0xff; 16]);
    }
}
