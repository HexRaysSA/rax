//! Boot protocol encoding, admission and transfer. Offsets are literals from
//! the protocol, not this module's constants.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// A file that is removed when the test ends.
pub(in crate::machine::x86_64::pc) struct TempImage(PathBuf);

impl TempImage {
    pub(in crate::machine::x86_64::pc) fn new(bytes: &[u8]) -> Self {
        Self::create(|path| std::fs::write(path, bytes))
    }

    /// Chooses a path and has `fill` create the file there.
    fn create(fill: impl FnOnce(&Path) -> std::io::Result<()>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "rax-linux-boot-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        // A write that fails, for example on a full disk, still creates the
        // file. The value exists first so that the panic removes it.
        let image = Self(path);
        if let Err(error) = fill(&image.0) {
            panic!("failed to write test image {}: {error}", image.0.display());
        }
        image
    }

    pub(in crate::machine::x86_64::pc) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempImage {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Bytes without a short period, so a shifted copy is detected.
pub(in crate::machine::x86_64::pc) fn pattern(len: usize) -> Vec<u8> {
    (0..len as u32)
        .map(|index| (index.wrapping_mul(0x9e37_79b1) >> 24) as u8)
        .collect()
}

/// A protocol 2.15 bzImage with `kernel` after its setup sectors. Header bytes
/// that no field below names hold a pattern.
pub(in crate::machine::x86_64::pc) fn bzimage(setup_sects: u8, kernel: &[u8]) -> Vec<u8> {
    let sectors = if setup_sects == 0 { 4 } else { setup_sects };
    let mut image = pattern((usize::from(sectors) + 1) * 512);
    image[0x1f1] = setup_sects;
    image[0x202..0x206].copy_from_slice(b"HdrS");
    image[0x206..0x208].copy_from_slice(&0x020fu16.to_le_bytes());
    image[0x211] = 0x01;
    image[0x214..0x218].copy_from_slice(&0x0010_0000u32.to_le_bytes());
    image[0x22c..0x230].copy_from_slice(&0x7fff_ffffu32.to_le_bytes());
    image.extend_from_slice(kernel);
    image
}

/// Guest memory filled with 0xff, so untouched bytes are recognizable.
fn stale_memory(ranges: &[(u64, usize)]) -> GuestMemoryMmap {
    let ranges: Vec<_> = ranges
        .iter()
        .map(|(start, len)| (GuestAddress(*start), *len))
        .collect();
    let mem = GuestMemoryMmap::from_ranges(&ranges).unwrap();
    for (start, len) in ranges {
        mem.write_slice(&vec![0xff; len], start).unwrap();
    }
    mem
}

fn read(mem: &GuestMemoryMmap, address: u64, len: usize) -> Vec<u8> {
    let mut bytes = vec![0; len];
    mem.read_slice(&mut bytes, GuestAddress(address)).unwrap();
    bytes
}

fn kernel_load_error<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected a kernel load error"),
        Err(Error::KernelLoad(text)) => text,
        Err(other) => panic!("expected a kernel load error, got {other}"),
    }
}

fn command_line_error(text: &str) -> String {
    match Cmdline::new(text) {
        Ok(_) => panic!("expected a configuration error"),
        Err(Error::InvalidConfig(text)) => text,
        Err(other) => panic!("expected a configuration error, got {other}"),
    }
}

fn parse_error(image: Vec<u8>) -> String {
    kernel_load_error(BzImage::parse(&BootImage::Bytes(image)))
}

/// The message of the panic that `test` ends with.
fn panic_message(test: impl FnOnce()) -> String {
    let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(test)).unwrap_err();
    *payload.downcast::<String>().unwrap()
}

#[test]
fn temporary_image_is_removed_when_its_test_panics() {
    let mut path = PathBuf::new();
    let message = panic_message(|| {
        let image = TempImage::new(b"image");
        path = image.path().to_path_buf();
        assert_eq!(std::fs::read(&path).unwrap(), b"image");
        panic!("failed test of {}", path.display());
    });
    assert_eq!(message, format!("failed test of {}", path.display()));
    assert!(!path.exists(), "{} was left behind", path.display());
}

#[test]
fn temporary_image_names_and_removes_a_file_it_cannot_complete() {
    let mut partial = PathBuf::new();
    let message = panic_message(|| {
        TempImage::create(|path| {
            partial = path.to_path_buf();
            std::fs::write(path, b"part of an image")?;
            Err(std::io::ErrorKind::StorageFull.into())
        });
    });
    assert!(!partial.exists(), "{} was left behind", partial.display());
    assert_eq!(
        message,
        format!(
            "failed to write test image {}: no storage space",
            partial.display()
        )
    );
}

#[test]
fn command_line_is_trimmed_terminated_and_written_once() {
    let mem = stale_memory(&[(0, 0x3000)]);
    let cmdline = Cmdline::new(" \t\n console=ttyS0  init=\"/a b\" -- x~ \r\n").unwrap();
    let expected = b"console=ttyS0  init=\"/a b\" -- x~\0";

    assert_eq!(cmdline.size() as usize, expected.len());
    cmdline.write(&mem, GuestAddress(0x1000)).unwrap();
    assert_eq!(read(&mem, 0x1000, expected.len()), expected);
    assert_eq!(read(&mem, 0xfff, 1), [0xff]);
    assert_eq!(read(&mem, 0x1000 + expected.len() as u64, 1), [0xff]);

    let empty = Cmdline::new(" \n").unwrap();
    assert_eq!(empty.size(), 1);
    empty.write(&mem, GuestAddress(0x1000)).unwrap();
    assert_eq!(read(&mem, 0x1000, 2), [0, b'o']);
}

#[test]
fn command_line_holds_4095_bytes_and_its_nul() {
    let longest = Cmdline::new(&format!("  {}  ", "x".repeat(4095))).unwrap();
    assert_eq!(longest.size(), 4096);

    let error = command_line_error(&"x".repeat(4096));
    assert_eq!(
        error,
        "kernel command line has 4096 bytes, more than the limit of 4095"
    );
}

#[test]
fn command_line_rejects_everything_but_printable_ascii() {
    for rejected in ['\0', '\t', '\n', '\x1f', '\x7f', '\u{a0}', '\u{e9}'] {
        let error = command_line_error(&format!("a{rejected}b"));
        assert_eq!(
            error,
            format!("kernel command line contains {rejected:?}, which is not printable ASCII")
        );
    }
    assert!(Cmdline::new("! ~").is_ok());
}

#[test]
fn command_line_must_end_inside_guest_memory() {
    let mem = stale_memory(&[(0, 0x1000)]);
    let cmdline = Cmdline::new("quiet").unwrap();

    let error = kernel_load_error(cmdline.write(&mem, GuestAddress(0xffb)));
    assert_eq!(
        error,
        "kernel command line (6 bytes at 0xffb) does not fit in guest memory"
    );
    assert_eq!(read(&mem, 0xffb, 5), [0xff; 5], "nothing may be written");

    cmdline.write(&mem, GuestAddress(0xffa)).unwrap();
    assert_eq!(read(&mem, 0xffa, 6), b"quiet\0");
}

#[test]
fn setup_header_fields_have_their_protocol_offsets() {
    let mut header = SetupHeader::default();
    header.set_type_of_loader(0x11);
    header.set_loadflags(0x22);
    header.set_code32_start(0x3334_3536);
    header.set_ramdisk_image(0x4344_4546);
    header.set_ramdisk_size(0x5354_5556);
    header.set_cmd_line_ptr(0x6364_6566);
    header.set_cmdline_size(0x7374_7576);
    header.set_pref_address(0x8182_8384_8586_8788);

    let mut expected = vec![0; 0x1000];
    expected[0x210] = 0x11;
    expected[0x211] = 0x22;
    expected[0x214..0x218].copy_from_slice(&[0x36, 0x35, 0x34, 0x33]);
    expected[0x218..0x21c].copy_from_slice(&[0x46, 0x45, 0x44, 0x43]);
    expected[0x21c..0x220].copy_from_slice(&[0x56, 0x55, 0x54, 0x53]);
    expected[0x228..0x22c].copy_from_slice(&[0x66, 0x65, 0x64, 0x63]);
    expected[0x238..0x23c].copy_from_slice(&[0x76, 0x75, 0x74, 0x73]);
    expected[0x258..0x260].copy_from_slice(&[0x88, 0x87, 0x86, 0x85, 0x84, 0x83, 0x82, 0x81]);
    assert_eq!(header.0, expected[0x1f1..0x1f1 + 123]);
    assert_eq!(header.loadflags(), 0x22);
    assert_eq!(header.code32_start(), 0x3334_3536);

    let mut image = bzimage(7, &[]);
    image[0x206..0x208].copy_from_slice(&[0x0d, 0x02]);
    image[0x211] = 0x81;
    image[0x22c..0x230].copy_from_slice(&[0x01, 0x02, 0x03, 0x04]);
    image[0x260..0x264].copy_from_slice(&[0x05, 0x06, 0x07, 0x08]);
    let mut header = SetupHeader::default();
    header.0.copy_from_slice(&image[0x1f1..0x1f1 + 123]);
    assert_eq!(header.setup_sects(), 7);
    assert_eq!(header.header(), *b"HdrS");
    assert_eq!(header.version(), 0x020d);
    assert_eq!(header.loadflags(), 0x81);
    assert_eq!(header.initrd_addr_max(), 0x0403_0201);
    assert_eq!(header.init_size(), 0x0807_0605);
}

#[test]
fn zero_page_replaces_every_stale_byte_and_no_other() {
    let mem = stale_memory(&[(0, 0x3000)]);
    let mut header = SetupHeader::default();
    header.0.copy_from_slice(&pattern(123));
    let mut page = ZeroPage::new(&header);
    page.set_e820(&[
        E820Entry {
            addr: 0x0102_0304_0506_0708,
            size: 0x1112_1314_1516_1718,
            type_: 0x2122_2324,
        },
        E820Entry {
            addr: 1,
            size: 2,
            type_: 3,
        },
    ])
    .unwrap();
    page.write(&mem, GuestAddress(0x1000)).unwrap();

    let mut expected = vec![0; 0x1000];
    // screen_info: mode 3, 80 columns, 25 lines, VGA, 16 scan lines.
    expected[0x06] = 3;
    expected[0x07] = 80;
    expected[0x0e] = 25;
    expected[0x0f] = 1;
    expected[0x10] = 16;
    expected[0x1e8] = 2;
    expected[0x1f1..0x1f1 + 123].copy_from_slice(&pattern(123));
    expected[0x2d0..0x2d0 + 20].copy_from_slice(&[
        0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01, //
        0x18, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12, 0x11, //
        0x24, 0x23, 0x22, 0x21,
    ]);
    expected[0x2e4] = 1;
    expected[0x2ec] = 2;
    expected[0x2f4] = 3;
    let written = read(&mem, 0x1000, 0x1000);
    assert_eq!(written, expected);
    assert!(written[0xcd0..].iter().all(|byte| *byte == 0));
    assert_eq!(read(&mem, 0xfff, 1), [0xff]);
    assert_eq!(read(&mem, 0x2000, 1), [0xff]);
}

#[test]
fn zero_page_must_fit_in_guest_memory() {
    let mem = stale_memory(&[(0, 0x2000)]);
    let page = ZeroPage::new(&SetupHeader::default());

    let error = kernel_load_error(page.write(&mem, GuestAddress(0x1001)));
    assert_eq!(
        error,
        "zero page (4096 bytes at 0x1001) does not fit in guest memory"
    );
    assert_eq!(read(&mem, 0, 0x2000), vec![0xff; 0x2000]);
    assert!(page.write(&mem, GuestAddress(u64::MAX - 7)).is_err());

    page.write(&mem, GuestAddress(0x1000)).unwrap();
}

#[test]
fn memory_map_holds_128_entries() {
    let entry = E820Entry {
        addr: 0,
        size: 0,
        type_: 0x5a5a_5a5a,
    };
    let mut page = ZeroPage::new(&SetupHeader::default());
    page.set_e820(&[entry; 128]).unwrap();
    assert_eq!(page.0[0x1e8], 128);
    // The last entry's type, and the byte after the table.
    assert_eq!(page.0[0xccc..0xcd0], [0x5a; 4]);
    assert_eq!(page.0[0xcd0], 0);

    let error = kernel_load_error(page.set_e820(&[entry; 129]));
    assert_eq!(
        error,
        "memory map has 129 entries, but the zero page holds 128"
    );
}

#[test]
fn bzimage_is_detected_by_its_signature() {
    let image = bzimage(1, &[]);
    assert!(BzImage::detect(&BootImage::Bytes(image.clone())).unwrap());
    assert!(!BzImage::detect(&BootImage::Bytes(image[..0x205].to_vec())).unwrap());
    let mut unsigned = image;
    unsigned[0x205] = b's';
    assert!(!BzImage::detect(&BootImage::Bytes(unsigned.clone())).unwrap());
    assert_eq!(parse_error(unsigned), "bzImage lacks its HdrS signature");
}

#[test]
fn bzimage_rejects_images_it_cannot_load() {
    // The 123-byte header ends at 0x26c.
    let mut image = bzimage(1, &[]);
    image.truncate(0x26b);
    assert_eq!(
        parse_error(image),
        "bzImage has 619 bytes and ends inside its setup header"
    );
    let mut image = bzimage(1, &[]);
    image.truncate(0x26c);
    assert_eq!(
        parse_error(image),
        "bzImage has 620 bytes and ends inside its 1024 bytes of setup code"
    );

    let mut image = bzimage(1, &[]);
    image[0x206..0x208].copy_from_slice(&0x01ffu16.to_le_bytes());
    assert_eq!(
        parse_error(image),
        "bzImage boot protocol 0x01ff is older than 0x0200"
    );

    let mut image = bzimage(1, &[]);
    image[0x211] = 0xfe;
    assert_eq!(
        parse_error(image),
        "bzImage kernel must load below 1 MiB (LOADED_HIGH is clear)"
    );

    for (setup_sects, setup_bytes) in [(0u8, 2560), (4, 2560), (255, 131_072)] {
        let mut image = bzimage(setup_sects, &[]);
        assert_eq!(image.len(), setup_bytes);
        image.pop();
        assert_eq!(
            parse_error(image),
            format!(
                "bzImage has {} bytes and ends inside its {setup_bytes} bytes of setup code",
                setup_bytes - 1
            )
        );
    }
}

#[test]
fn bzimage_accepts_the_oldest_protocol_and_every_setup_size() {
    let kernel = pattern(777);
    for setup_sects in [0, 1, 4, 27, 255] {
        let mut image = bzimage(setup_sects, &kernel);
        image[0x206..0x208].copy_from_slice(&0x0200u16.to_le_bytes());
        let mem = stale_memory(&[(0, 0x3000)]);
        let source = BootImage::Bytes(image.clone());
        let parsed = BzImage::parse(&source).unwrap();
        assert_eq!(parsed.kernel_bytes(), 777, "setup_sects={setup_sects}");

        let header = parsed.load(&mem, GuestAddress(0x1000)).unwrap();
        assert_eq!(read(&mem, 0x1000, 777), kernel, "setup_sects={setup_sects}");
        assert_eq!(read(&mem, 0xfff, 1), [0xff]);
        assert_eq!(read(&mem, 0x1000 + 777, 1), [0xff]);
        // Only code32_start changes, to the load address.
        let mut expected = image[0x1f1..0x1f1 + 123].to_vec();
        expected[0x214 - 0x1f1..0x218 - 0x1f1].copy_from_slice(&0x1000u32.to_le_bytes());
        assert_eq!(header.0, expected[..]);
    }
}

#[test]
fn bzimage_kernel_may_end_with_guest_memory_but_not_past_it() {
    let kernel = pattern(0x1801);
    let mem = stale_memory(&[(0, 0x2000), (0x2000, 0x1000)]);

    let image = BootImage::Bytes(bzimage(1, &kernel));
    let error = kernel_load_error(
        BzImage::parse(&image)
            .unwrap()
            .load(&mem, GuestAddress(0x1800)),
    );
    assert_eq!(
        error,
        "bzImage kernel (6145 bytes at 0x1800) does not fit in guest memory"
    );
    assert_eq!(read(&mem, 0, 0x3000), vec![0xff; 0x3000]);

    // One byte less fits, and spans both memory regions.
    let image = BootImage::Bytes(bzimage(1, &kernel[..0x1800]));
    BzImage::parse(&image)
        .unwrap()
        .load(&mem, GuestAddress(0x1800))
        .unwrap();
    assert_eq!(read(&mem, 0x1800, 0x1800), kernel[..0x1800]);
    assert_eq!(read(&mem, 0x17ff, 1), [0xff]);
}

#[test]
fn bzimage_without_a_kernel_loads_nothing() {
    let mem = stale_memory(&[(0, 0x2000)]);
    let image = BootImage::Bytes(bzimage(1, &[]));
    let parsed = BzImage::parse(&image).unwrap();
    assert_eq!(parsed.kernel_bytes(), 0);
    let header = parsed.load(&mem, GuestAddress(0x1000)).unwrap();
    assert_eq!(header.code32_start(), 0x1000);
    assert_eq!(read(&mem, 0, 0x2000), vec![0xff; 0x2000]);
}

#[test]
fn bzimage_load_address_fits_code32_start() {
    let mem = stale_memory(&[(0x1_0000_0000, 0x1000)]);
    let image = BootImage::Bytes(bzimage(1, &[1, 2, 3]));
    let error = kernel_load_error(
        BzImage::parse(&image)
            .unwrap()
            .load(&mem, GuestAddress(0x1_0000_0000)),
    );
    assert_eq!(error, "bzImage load address 0x100000000 is above 4 GiB");
    assert_eq!(read(&mem, 0x1_0000_0000, 3), [0xff; 3]);
}

#[test]
fn image_files_and_buffers_read_alike() {
    let contents = pattern(5000);
    let file = TempImage::new(&contents);
    let opened = BootImage::open(file.path()).unwrap();
    assert!(matches!(opened, BootImage::File { .. }));

    for image in [opened, BootImage::Bytes(contents.clone())] {
        assert_eq!(image.len(), 5000);
        let mut middle = [0; 100];
        image.read_at(4900, &mut middle).unwrap();
        assert_eq!(middle, contents[4900..]);
        assert!(image.read_at(4901, &mut middle).is_err());
        assert!(image.read_at(u64::MAX, &mut middle).is_err());

        let mut tail = [0; 4];
        tail.copy_from_slice(&contents[4996..]);
        assert!(image.has_magic(4996, tail).unwrap());
        assert!(!image.has_magic(4997, tail).unwrap());

        // The two regions make the copy span a memory boundary.
        let mem = stale_memory(&[(0, 0x1000), (0x1000, 0x1000)]);
        image
            .copy_to_guest(123..4567, &mem, GuestAddress(0x800), "image")
            .unwrap();
        assert_eq!(read(&mem, 0x800, 4444), contents[123..4567]);
        assert_eq!(read(&mem, 0x7ff, 1), [0xff]);
        assert_eq!(read(&mem, 0x800 + 4444, 1), [0xff]);

        let error =
            kernel_load_error(image.copy_to_guest(4000..5001, &mem, GuestAddress(0), "image"));
        assert!(
            error.starts_with("failed to copy image to guest memory: "),
            "{error}"
        );
        assert_eq!(image.into_bytes().unwrap(), contents);
    }
}

/// The file is short, so no file system has to accept these lengths.
#[test]
fn image_too_long_for_host_memory_is_an_error() {
    let file = TempImage::new(b"\x7fELF");
    // Both exceed the address space, so no overcommit policy grants them.
    for len in [1 << 62, u64::MAX] {
        let image = BootImage::File {
            file: std::fs::File::open(file.path()).unwrap(),
            len,
        };
        let error = image.into_bytes().unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::OutOfMemory, "{len:#x}");
    }
}

#[test]
fn buffered_reader_matches_a_direct_copy_across_its_buffer_size() {
    let contents = pattern(image::BufferedReader::BUFFER_BYTES * 2 + 77);
    let file = TempImage::new(&contents);
    let opened = std::fs::File::open(file.path()).unwrap();
    let mem = stale_memory(&[(0, contents.len() + 1)]);

    let mut reader = image::BufferedReader::new(&opened);
    image::fill_guest(&mem, GuestAddress(1), contents.len(), &mut reader).unwrap();
    assert!(read(&mem, 1, contents.len()) == contents);
    assert_eq!(read(&mem, 0, 1), [0xff]);

    // The file is exhausted.
    assert!(image::fill_guest(&mem, GuestAddress(0), 1, &mut reader).is_err());
}

#[cfg(unix)]
#[test]
fn direct_reader_reports_operating_system_errors() {
    let file = TempImage::new(b"data");
    let write_only = std::fs::OpenOptions::new()
        .write(true)
        .open(file.path())
        .unwrap();
    let mem = stale_memory(&[(0, 0x1000)]);
    let mut reader = image::DirectReader(&write_only);
    let error = image::fill_guest(&mem, GuestAddress(0), 4, &mut reader).unwrap_err();
    assert!(
        matches!(
            &error,
            vm_memory::GuestMemoryError::IOError(source)
                if source.raw_os_error() == Some(libc::EBADF)
        ),
        "{error:?}"
    );
    assert_eq!(read(&mem, 0, 4), [0xff; 4]);
}

/// Process substitution, `--kernel <(zcat vmlinuz.gz)`, supplies a pipe.
#[cfg(target_os = "linux")]
#[test]
fn image_from_a_pipe_is_buffered() {
    use std::io::Write;
    use std::os::fd::AsRawFd;

    let contents = bzimage(1, &pattern(300));
    let (reader, mut writer) = std::io::pipe().unwrap();
    writer.write_all(&contents).unwrap();
    drop(writer);

    let path = format!("/proc/self/fd/{}", reader.as_raw_fd());
    let image = BootImage::open(Path::new(&path)).unwrap();
    assert!(matches!(&image, BootImage::Bytes(bytes) if *bytes == contents));
}

#[test]
fn opening_a_directory_or_a_missing_file_fails() {
    let directory = std::env::temp_dir();
    assert!(BootImage::open(&directory).is_err());
    assert!(BootImage::open(&directory.join("rax-linux-boot-missing")).is_err());
}
