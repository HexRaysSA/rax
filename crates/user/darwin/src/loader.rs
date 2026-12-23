//! Loading a Mach-O program into a fresh address space (`exec`).
//!
//! [`load`] performs what `exec_mach_imgact` does after the image
//! activators have chosen a slice: map the executable (`load_machfile`),
//! map the dynamic linker after it (`load_dylinker`), reserve the stack
//! (`create_unix_stack`), map the commpage (`vm_map_exec`), build the
//! `apple[]` strings (`exec_add_apple_strings`), and copy the argument
//! vectors onto the stack (`exec_copyout_strings`), pushing the
//! executable's Mach-O header address for `dyld`. ASLR is disabled, as for
//! a process spawned with `_POSIX_SPAWN_DISABLE_ASLR`: every slide is zero.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::abi::DarwinAbi;
use super::commpage::{self, MachineInfo};
use super::filesystem::Vfs;
use super::memory::{self, VmFlags};
use super::stack::{self, StackError, StackStrings};
use rax_user_core::image::macho::{
    self, EntryCommand, ImageRole, LoadOptions, MachOError, MachOImage, ThreadState,
};
use rax_user_core::mm::{AddressSpace, Backing, BytesSource, Mapping, MmError, Perms};
use rax_user_core::supplied_fs::Entry;

/// `DFLSSIZ`: the default `RLIMIT_STACK` soft limit (8 MiB, less one
/// 16 KiB page on Apple silicon).
pub fn default_stack_limit(abi: DarwinAbi) -> u64 {
    match abi {
        DarwinAbi::X86_64 => 8 << 20,
        DarwinAbi::Arm64 => (8 << 20) - (16 << 10),
    }
}

/// The path `load_dylinker` requires (`DEFAULT_DYLD_PATH`).
pub const DYLD_PATH: &str = "/usr/lib/dyld";

/// The Mach-O parser needs a contiguous image. This also covers the
/// installed Xcode Clang and Swift compiler binaries, which exceed 64 MiB.
#[cfg(target_os = "macos")]
const MAX_INSTALLED_IMAGE_BYTES: u64 = 256 << 20;

/// An executable file read for `exec`.
#[derive(Clone)]
pub struct ImageFile {
    /// Guest path.
    pub path: String,
    /// Host path it was read from.
    pub host_path: PathBuf,
    /// The guest path the kernel names the file by (`vn_getpath`: its
    /// canonical path), which names its mappings.
    pub vnode_path: String,
    /// Contents.
    pub bytes: Arc<[u8]>,
    /// `(st_dev, st_ino)` of the file.
    pub file_id: (u64, u64),
    /// The offset and size of the fat slice `exec` chose, when it chose
    /// one (`None`: the loader grades the file itself).
    pub slice: Option<(u64, u64)>,
}

impl fmt::Debug for ImageFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ImageFile")
            .field("path", &self.path)
            .field("len", &self.bytes.len())
            .finish()
    }
}

impl ImageFile {
    pub(super) fn selected_slice(&self, abi: DarwinAbi) -> Result<(u64, &[u8]), MachOError> {
        match self.slice {
            Some((offset, size)) => {
                let range = usize::try_from(offset).ok().zip(usize::try_from(size).ok());
                let bytes = range
                    .and_then(|(o, n)| self.bytes.get(o..o.checked_add(n)?))
                    .ok_or(MachOError::NotMachO)?;
                Ok((offset, bytes))
            }
            None => macho::select_slice(&self.bytes, abi.host_cpu()),
        }
    }

    /// Load a system image from the selected namespace. A host root is strict
    /// for these images; a supplied namespace never falls back to host files.
    pub fn read_system(path: &str, vfs: &Vfs) -> std::io::Result<Self> {
        if vfs.is_closed() {
            Self::from_supplied(path, vfs)
        } else {
            Self::read(path, &vfs.system_path(path)?, vfs)
        }
    }

    /// An executable supplied as owned bytes, without a host-file association.
    pub fn new(bytes: Vec<u8>, path: impl Into<String>) -> Self {
        let path = path.into();
        Self {
            vnode_path: path.clone(),
            path,
            host_path: PathBuf::new(),
            bytes: bytes.into(),
            file_id: (0, 0),
            slice: None,
        }
    }

    /// Read only from a closed supplied namespace, including dynamic linkers.
    /// The stable namespace inode identifies repeated reads of the same file.
    pub fn from_supplied(path: &str, vfs: &Vfs) -> std::io::Result<Self> {
        let (path, entry) = vfs.lookup(path.as_bytes(), b"/")?;
        Self::from_entry(path, entry)
    }

    pub(super) fn from_entry(path: String, entry: Entry) -> std::io::Result<Self> {
        let device =
            super::filesystem::ClosedVolume::for_entry(Some(path.as_bytes()), Some(&entry))
                .device();
        #[cfg(target_os = "macos")]
        let bytes = if entry.darwin_installed_file().is_some() {
            entry.bytes_with_limit(MAX_INSTALLED_IMAGE_BYTES)
        } else {
            entry.bytes()
        };
        #[cfg(not(target_os = "macos"))]
        let bytes = entry.bytes();
        Ok(Self {
            vnode_path: path.clone(),
            path,
            host_path: PathBuf::new(),
            bytes: bytes.map_err(std::io::Error::other)?,
            file_id: (device as u64, entry.ino),
            slice: None,
        })
    }

    /// Reads `host_path` as the executable at guest path `path`, seen
    /// through `vfs`.
    pub fn read(path: impl Into<String>, host_path: &Path, vfs: &Vfs) -> std::io::Result<Self> {
        if vfs.is_closed() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "supplied Darwin images must be read from their guest namespace",
            ));
        }
        #[cfg(not(unix))]
        {
            let _ = (path, host_path);
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "host-backed Darwin images require Unix host services",
            ))
        }
        #[cfg(unix)]
        {
            use std::io::Read;
            use std::os::fd::AsRawFd;
            use std::os::unix::fs::MetadataExt;
            let mut file = std::fs::File::open(host_path)?;
            let meta = file.metadata()?;
            let mut bytes = Vec::with_capacity(meta.len() as usize);
            file.read_to_end(&mut bytes)?;
            let vnode_path = vnode_path(vfs, file.as_raw_fd(), host_path);
            Ok(ImageFile {
                path: path.into(),
                host_path: host_path.to_path_buf(),
                vnode_path,
                bytes: bytes.into(),
                file_id: (meta.dev(), meta.ino()),
                slice: None,
            })
        }
    }
}

/// The guest path of the file open at host descriptor `fd` (read from
/// `host_path`) as the kernel names it.
#[cfg(unix)]
pub fn vnode_path(vfs: &Vfs, fd: i32, host_path: &Path) -> String {
    use std::os::unix::ffi::OsStrExt;
    let real = super::host::fd_path(fd).unwrap_or_else(|| {
        std::fs::canonicalize(host_path)
            .unwrap_or_else(|_| host_path.to_path_buf())
            .as_os_str()
            .as_bytes()
            .to_vec()
    });
    String::from_utf8_lossy(&vfs.guest_path(&real)).into_owned()
}

/// Why a program could not be loaded.
#[derive(Debug)]
pub enum LoadError {
    /// The image is not an executable the kernel accepts.
    Image(MachOError),
    /// The dynamic linker could not be read.
    Dylinker(String, std::io::Error),
    /// The dynamic linker is not acceptable.
    DylinkerImage(MachOError),
    /// A mapping failed.
    Memory(MmError),
    /// The stack could not be built.
    Stack(StackError),
}

impl LoadError {
    /// The `errno` `execve` reports.
    pub fn errno(&self) -> i32 {
        match self {
            LoadError::Image(e) | LoadError::DylinkerImage(e) => e.errno(),
            // get_macho_vnode: LOAD_ENOENT, otherwise LOAD_FAILURE.
            LoadError::Dylinker(_, e)
                if super::abi::Errno::from_io(e) == super::abi::Errno::ENOENT =>
            {
                2
            }
            LoadError::Dylinker(..) => 85,
            LoadError::Memory(_) => 12,
            LoadError::Stack(StackError::TooBig) => 7,
            LoadError::Stack(StackError::Fault(_)) => 14,
        }
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Image(e) => write!(f, "{e}"),
            LoadError::Dylinker(p, e) => write!(f, "cannot read dynamic linker {p}: {e}"),
            LoadError::DylinkerImage(e) => write!(f, "dynamic linker: {e}"),
            LoadError::Memory(e) => write!(f, "{e}"),
            LoadError::Stack(StackError::TooBig) => f.write_str("argument list too long"),
            LoadError::Stack(StackError::Fault(a)) => write!(f, "stack write faulted at {a:#x}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<MmError> for LoadError {
    fn from(e: MmError) -> Self {
        LoadError::Memory(e)
    }
}

/// The main thread's stack, as `main_stack=` reports it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MainStack {
    /// Top of the stack (`user_stack`).
    pub top: u64,
    /// Usable size (`user_stack_size`).
    pub size: u64,
    /// Base of the reservation, guard included (`user_stack_alloc`).
    pub alloc: u64,
    /// Size of the reservation (`user_stack_alloc_size`).
    pub alloc_size: u64,
}

/// A loaded program, ready for its first thread.
#[derive(Clone, Debug)]
pub struct LoadedProgram {
    /// The ABI.
    pub abi: DarwinAbi,
    /// The executable's guest path.
    pub path: String,
    /// The executable.
    pub main: MachOImage,
    /// The dynamic linker, when the executable uses one.
    pub dyld: Option<MachOImage>,
    /// Where the first thread starts.
    pub entry: u64,
    /// The register state `LC_UNIXTHREAD` supplies (dyld's when it runs
    /// the program).
    pub thread_state: Option<ThreadState>,
    /// The first thread's stack pointer.
    pub sp: u64,
    /// The main thread's stack.
    pub stack: MainStack,
    /// Where the initial stack's vectors are.
    pub layout: stack::StackLayout,
    /// The executable's Mach-O header address.
    pub mach_header: u64,
    /// `dyld`'s `__all_image_info` section (`TASK_DYLD_INFO`).
    pub all_image_info: Option<(u64, u64)>,
    /// The lowest address the process may map (the end of page zero).
    pub vm_min: u64,
    /// Where anonymous allocations start (after the executable and dyld).
    pub mmap_base: u64,
    /// The executable file.
    pub image: ImageFile,
}

/// What `exec` needs besides the image.
#[derive(Clone, Debug)]
pub struct ExecParams<'a> {
    /// `argv`.
    pub argv: &'a [Vec<u8>],
    /// `envp`.
    pub envp: &'a [Vec<u8>],
    /// The dynamic linker's file (read by the caller through the root).
    pub dyld: Option<&'a ImageFile>,
    /// `RLIMIT_STACK` soft limit.
    pub stack_limit: u64,
    /// Random bytes for the entropy strings (`stack_guard`,
    /// `malloc_entropy`, `ptr_munge`): 32 bytes.
    pub entropy: [u8; 32],
    /// The main thread's port name (`th_port=`).
    pub thread_port: u32,
    /// Machine facts for the commpage.
    pub machine: MachineInfo,
}

/// Selects the slice of `image` for `abi` and parses it as the main
/// executable.
pub fn parse_executable(
    image: &ImageFile,
    abi: DarwinAbi,
) -> Result<(u64, MachOImage), MachOError> {
    let (offset, slice) = image.selected_slice(abi)?;
    let img = MachOImage::parse(
        slice,
        &LoadOptions {
            host: abi.host_cpu(),
            role: ImageRole::Executable,
            slide: 0,
            slice_offset: offset,
        },
    )?;
    Ok((offset, img))
}

/// The ABI a file's best slice runs as, trying `preferred` first.
pub fn choose_abi(bytes: &[u8], preferred: Option<DarwinAbi>) -> Result<DarwinAbi, MachOError> {
    let order: Vec<DarwinAbi> = match preferred {
        Some(p) => vec![p],
        None => match macho::identify(bytes)? {
            macho::Identity::Thin(h) => {
                return DarwinAbi::from_cputype(h.cputype).ok_or(MachOError::Load(
                    macho::LoadReturn::BadArch,
                    "unsupported CPU type",
                ));
            }
            // A fat file: the host's own architecture first.
            macho::Identity::Fat => {
                if cfg!(target_arch = "x86_64") {
                    vec![DarwinAbi::X86_64, DarwinAbi::Arm64]
                } else {
                    vec![DarwinAbi::Arm64, DarwinAbi::X86_64]
                }
            }
        },
    };
    let mut last = MachOError::Load(macho::LoadReturn::BadArch, "no runnable slice");
    for abi in order {
        match macho::select_slice(bytes, abi.host_cpu()) {
            Ok(_) => return Ok(abi),
            Err(e) => last = e,
        }
    }
    Err(last)
}

fn map_segments(
    space: &AddressSpace,
    img: &MachOImage,
    file: &ImageFile,
    slice_offset: u64,
) -> Result<(), LoadError> {
    let source = Arc::new(BytesSource::new(file.bytes.clone()));
    for m in &img.mappings {
        let flags = VmFlags::new(m.maxprot, memory::VM_INHERIT_COPY, 0).bits();
        let name: Arc<str> = Arc::from(file.vnode_path.as_str());
        if m.file_len > 0 {
            space.map(
                m.vm_start,
                m.file_len,
                Mapping {
                    perms: memory::perms(m.initprot),
                    backing: Backing::Source {
                        source: source.clone(),
                        offset: slice_offset + m.file_start,
                    },
                    shared: false,
                    name: Some(name.clone()),
                    flags,
                },
            )?;
        }
        if m.zero_len > 0 {
            space.map(
                m.vm_start + m.file_len,
                m.zero_len,
                Mapping {
                    flags,
                    ..Mapping::anonymous(memory::perms(m.initprot)).named(name)
                },
            )?;
        }
    }
    Ok(())
}

fn hex_list(key: &str, values: &[u64]) -> Vec<u8> {
    let mut s = String::from(key);
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("{v:#x}"));
    }
    s.into_bytes()
}

/// Loads `image` into the empty `space` and builds the first thread's
/// stack.
pub fn load(
    space: &AddressSpace,
    abi: DarwinAbi,
    image: &ImageFile,
    params: &ExecParams<'_>,
) -> Result<LoadedProgram, LoadError> {
    let page = abi.page_size();
    let page_mask = page - 1;
    let (slice_offset, main) = parse_executable(image, abi).map_err(LoadError::Image)?;
    map_segments(space, &main, image, slice_offset)?;

    // The dynamic linker, after the executable.
    let mut dyld_img = None;
    let mut max_vm = main.max_vm_addr;
    if let Some(name) = &main.dylinker {
        // load_dylinker: release kernels load only /usr/lib/dyld.
        if name != DYLD_PATH {
            return Err(LoadError::Image(MachOError::Load(
                macho::LoadReturn::BadMachO,
                "the dynamic linker is not /usr/lib/dyld",
            )));
        }
        let file = params.dyld.ok_or_else(|| {
            LoadError::Dylinker(
                DYLD_PATH.into(),
                std::io::Error::from(std::io::ErrorKind::NotFound),
            )
        })?;
        let (offset, slice) = match macho::identify(&file.bytes)
            .map_err(LoadError::DylinkerImage)?
        {
            macho::Identity::Fat => {
                let arches =
                    macho::fat_arches(&file.bytes, page).map_err(LoadError::DylinkerImage)?;
                let a = macho::arch_for_cputype(&arches, abi.host_cpu(), abi.host_cpu().cputype)
                    .map_err(LoadError::DylinkerImage)?;
                let start = a.offset as usize;
                (
                    u64::from(a.offset),
                    &file.bytes[start..start + a.size as usize],
                )
            }
            macho::Identity::Thin(h) => {
                if h.cputype != abi.host_cpu().cputype {
                    return Err(LoadError::DylinkerImage(MachOError::Load(
                        macho::LoadReturn::BadArch,
                        "dyld is for another CPU",
                    )));
                }
                (0, &file.bytes[..])
            }
        };
        let d = MachOImage::parse(
            slice,
            &LoadOptions {
                host: abi.host_cpu(),
                role: ImageRole::Dylinker {
                    main_max_vm_addr: main.max_vm_addr,
                },
                slide: 0,
                slice_offset: offset,
            },
        )
        .map_err(LoadError::DylinkerImage)?;
        map_segments(space, &d, file, offset)?;
        max_vm = max_vm.max(d.max_vm_addr);
        dyld_img = Some(d);
    }

    // create_unix_stack.
    let top = main.user_stack;
    let mut stack = MainStack {
        top,
        size: main.user_stack_size,
        alloc: 0,
        alloc_size: 0,
    };
    if main.user_stack_alloc_size > 0 {
        let size = (main.user_stack_alloc_size + page_mask) & !page_mask;
        let base = (top - size) & !page_mask;
        space.map(
            base,
            top - base,
            Mapping {
                flags: VmFlags::new(
                    memory::VM_PROT_DEFAULT,
                    memory::VM_INHERIT_COPY,
                    memory::VM_MEMORY_STACK,
                )
                .bits(),
                ..Mapping::anonymous(Perms::READ | Perms::WRITE).named("[stack]")
            },
        )?;
        let prot_size = if stack.size == 0 {
            stack.size = params.stack_limit;
            (size.saturating_sub(stack.size)) & !page_mask
        } else {
            page
        };
        if prot_size > 0 {
            space.protect(base, prot_size, Perms::empty())?;
        }
        stack.alloc = base;
        stack.alloc_size = top - base;
    }

    // The commpage.
    for p in commpage::build(abi, &params.machine) {
        let perms = if p.exec {
            Perms::READ | Perms::EXEC
        } else {
            Perms::READ
        };
        space.map(
            p.addr,
            p.bytes.len() as u64,
            Mapping {
                perms,
                backing: Backing::Source {
                    source: Arc::new(BytesSource::new(p.bytes.into())),
                    offset: 0,
                },
                shared: false,
                name: Some(Arc::from("[commpage]")),
                flags: VmFlags::new(
                    if p.exec {
                        memory::VM_PROT_READ | memory::VM_PROT_EXECUTE
                    } else {
                        memory::VM_PROT_READ
                    },
                    memory::VM_INHERIT_SHARE,
                    0,
                )
                .bits(),
            },
        )?;
    }

    // exec_add_apple_strings.
    let e = &params.entropy;
    let word = |i: usize| u64::from_le_bytes(e[8 * i..8 * i + 8].try_into().expect("8 bytes"));
    // The stack guard embeds a NUL in its second byte.
    let guard = word(0) & !(0xff << 8);
    let mut apple = vec![
        format!("pfz={:#x}", commpage::text_address(abi)).into_bytes(),
        hex_list("stack_guard=", &[guard]),
        hex_list("malloc_entropy=", &[word(1), word(2)]),
        hex_list("ptr_munge=", &[word(3)]),
        hex_list(
            "main_stack=",
            &[stack.top, stack.size, stack.alloc, stack.alloc_size],
        ),
        hex_list("executable_file=", &[image.file_id.0, image.file_id.1]),
    ];
    if let Some(d) = params.dyld
        && dyld_img.is_some()
    {
        apple.push(hex_list("dyld_file=", &[d.file_id.0, d.file_id.1]));
    }
    apple.push(format!("th_port={:#x}", params.thread_port).into_bytes());
    apple.push(b"security_config=0x0".to_vec());

    let strings = StackStrings {
        exec_path: image.path.clone().into_bytes(),
        argv: params.argv.to_vec(),
        envp: params.envp.to_vec(),
        apple,
    };
    let mh = dyld_img.as_ref().map(|_| main.mach_header);
    let layout = stack::write(space, &strings, top, mh).map_err(LoadError::Stack)?;

    let (entry, thread_state) = match &dyld_img {
        Some(d) => (
            d.entry_point.unwrap_or(0),
            match &d.entry {
                Some(EntryCommand::UnixThread(s)) => Some(s.clone()),
                _ => None,
            },
        ),
        None => (
            main.entry_point.unwrap_or(0),
            match &main.entry {
                Some(EntryCommand::UnixThread(s)) => Some(s.clone()),
                _ => None,
            },
        ),
    };
    let all_image_info = dyld_img.as_ref().and_then(|d| d.all_image_info);
    let mmap_base = (max_vm + page_mask) & !page_mask;
    Ok(LoadedProgram {
        abi,
        path: image.path.clone(),
        mach_header: main.mach_header,
        vm_min: main.pagezero_end,
        main,
        dyld: dyld_img,
        entry,
        thread_state,
        sp: layout.sp,
        stack,
        layout,
        all_image_info,
        mmap_base,
        image: image.clone(),
    })
}

#[cfg(all(test, target_os = "macos"))]
mod installed_images {
    use super::*;
    use crate::abi::Errno;
    use rax_user_core::mm::HostFileSource;
    use rax_user_core::supplied_fs::Kind;
    use rax_user_core::test_support::backing::TestFile;

    fn backed_image(fixture: &TestFile, installed: bool) -> std::io::Result<ImageFile> {
        let backing = HostFileSource::new(std::fs::File::open(&fixture.path)?)?;
        let backing = if installed {
            backing.for_darwin_installed()
        } else {
            backing
        };
        let entry = Entry {
            ino: 42,
            kind: Kind::Backed(Arc::new(backing)),
        };
        ImageFile::from_entry("/tool".into(), entry)
    }

    #[test]
    fn only_installed_images_can_exceed_the_generic_copy_limit() {
        let fixture = TestFile::new(b"executable", (64 << 20) + 1);
        assert_eq!(
            Errno::from(backed_image(&fixture, false).unwrap_err()),
            Errno::EFBIG
        );
        let image = backed_image(&fixture, true).unwrap();
        assert_eq!(image.bytes.len(), (64 << 20) + 1);
        assert_eq!(&image.bytes[..10], b"executable");
        assert_eq!(image.bytes.last(), Some(&0));
        drop(image);

        let oversized = TestFile::new(b"executable", MAX_INSTALLED_IMAGE_BYTES + 1);
        assert_eq!(
            Errno::from(backed_image(&oversized, true).unwrap_err()),
            Errno::EFBIG
        );
    }
}
