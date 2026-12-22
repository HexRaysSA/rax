use super::*;

#[test]
fn closed_bulk_directory_attributes_page_and_preserve_failed_cursor() {
    use crate::{
        abi::{Errno, tables::nr},
        arch::Rv,
        io::O_RDONLY,
        syscall::{Ctx, bsd},
    };

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut process = process(abi);
        let files = process
            .proc
            .vfs
            .files()
            .unwrap()
            .with_file("/listing/file".into(), Arc::from(&b"x"[..]))
            .unwrap()
            .with_file("/listing/sub/child".into(), Arc::from(&b"z"[..]))
            .unwrap()
            .with_native_symlink("/listing/link", "/listing/file")
            .unwrap();
        process.proc.vfs = Vfs::supplied(files);
        let (_, mut thread) = process.proc.threads.pop_first().unwrap();
        let path = thread.cpu.sp() - 512;
        let list = path + 32;
        let buffer = path + 64;
        let mut ctx = Ctx {
            proc: &mut process.proc,
            thread: &mut thread,
            nr: i64::from(nr::GETATTRLISTBULK),
            pc: ENTRY,
        };
        ctx.write(path, b"/listing\0").unwrap();
        let mut request = [0; 24];
        request[0] = 5;
        request[4..8].copy_from_slice(&0x8200_000bu32.to_le_bytes());
        request[16] = 1;
        ctx.write(list, &request).unwrap();

        let call = |ctx: &mut Ctx<'_>, number, args: &[u64]| {
            let mut registers = [0; 8];
            registers[..args.len()].copy_from_slice(args);
            bsd::call(ctx, number, &registers)
        };
        let fd = call(&mut ctx, nr::OPEN, &[path, u64::from(O_RDONLY)])
            .unwrap()
            .0;
        let bulk = |ctx: &mut Ctx<'_>, output, size| {
            call(ctx, nr::GETATTRLISTBULK, &[fd, list, output, size, 8])
        };
        assert_eq!(bulk(&mut ctx, buffer, 0), Err(Errno::EINVAL));
        assert_eq!(bulk(&mut ctx, buffer, 1), Err(Errno::ERANGE));
        assert_eq!(bulk(&mut ctx, 1, 64), Err(Errno::EFAULT));
        let check = |ctx: &mut Ctx<'_>, name: &[u8], length, kind, file_bits| {
            assert_eq!(bulk(ctx, buffer, 64), Ok(Rv::one(1)));
            assert_eq!(ctx.read_u32(buffer).unwrap(), length);
            assert_eq!(ctx.read_u32(buffer + 4).unwrap(), 0x8200_000b);
            assert_eq!(ctx.read_u32(buffer + 16).unwrap(), file_bits);
            assert_eq!(ctx.read_u32(buffer + 36).unwrap(), kind);
            let relative = u64::from(ctx.read_u32(buffer + 24).unwrap());
            let name_bytes = ctx.read_u32(buffer + 28).unwrap() as usize;
            assert_eq!(ctx.read(buffer + 24 + relative, name_bytes).unwrap(), name);
        };
        check(&mut ctx, b"file\0", 64, 1, 1);
        check(&mut ctx, b"link\0", 64, 5, 1);
        check(&mut ctx, b"sub\0", 56, 2, 0);
        assert_eq!(bulk(&mut ctx, buffer, 64), Ok(Rv::one(0)));
        assert_eq!(bulk(&mut ctx, buffer, 64), Ok(Rv::one(0)));
        assert_eq!(call(&mut ctx, nr::LSEEK, &[fd, 0, 0]), Ok(Rv::one(0)));
        check(&mut ctx, b"file\0", 64, 1, 1);
    }
}

#[test]
fn closed_supplied_statfs_reports_read_only_volume_by_path_and_descriptor() {
    use crate::{
        abi::{Errno, tables::nr, types::STATFS64_SIZE},
        arch::Rv,
        io::{O_CLOEXEC, O_DIRECTORY, O_NONBLOCK, O_RDONLY},
        syscall::{Ctx, bsd},
    };
    use rax_user_core::supplied_fs::WorkspaceFlavor;

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut process = process(abi);
        let files = process
            .proc
            .vfs
            .files()
            .unwrap()
            .with_file("/library/file".into(), Arc::from(&b"x"[..]))
            .unwrap();
        let workspace = files.with_temp_workspace(WorkspaceFlavor::Darwin);
        let (_, mut thread) = process.proc.threads.pop_first().unwrap();
        let path = thread.cpu.sp() - 4096;
        let out = path + 64;
        let mut ctx = Ctx {
            proc: &mut process.proc,
            thread: &mut thread,
            nr: i64::from(nr::FSTATFS64),
            pc: ENTRY,
        };
        let stat =
            |ctx: &mut Ctx<'_>, call, input| bsd::call(ctx, call, &[input, out, 0, 0, 0, 0, 0, 0]);
        let flags = u64::from(O_RDONLY | O_NONBLOCK | O_DIRECTORY | O_CLOEXEC);
        let mut ids = Vec::new();
        for (files, name, mount, expected_flags) in [
            (files, &b"/library\0"[..], &b"/\0"[..], 0x1001),
            (workspace, &b"/tmp\0"[..], &b"/tmp\0"[..], 0x1000),
        ] {
            ctx.proc.vfs = Vfs::supplied(files);
            ctx.write(path, name).unwrap();
            let fd = bsd::call(&mut ctx, nr::OPEN, &[path, flags, 0, 0, 0, 0, 0, 0])
                .unwrap()
                .0;
            assert_eq!(stat(&mut ctx, nr::FSTATFS64, fd), Ok(Rv::one(0)));
            let descriptor_stat = ctx.read(out, STATFS64_SIZE).unwrap();
            assert_eq!(ctx.read_u32(out + 64).unwrap(), expected_flags);
            assert_eq!(ctx.read(out + 88, mount.len()).unwrap(), mount);
            ids.push(descriptor_stat[48..56].to_vec());
            assert_eq!(stat(&mut ctx, nr::STATFS64, path), Ok(Rv::one(0)));
            assert_eq!(ctx.read(out, STATFS64_SIZE).unwrap(), descriptor_stat);
        }
        assert_ne!(ids[0], ids[1], "{abi:?}");
        assert_eq!(stat(&mut ctx, nr::FSTATFS64, u64::MAX), Err(Errno::EBADF));
        ctx.write(path, b"/missing\0").unwrap();
        assert_eq!(stat(&mut ctx, nr::STATFS64, path), Err(Errno::ENOENT));
    }
}

#[test]
fn closed_getfsstat_enumerates_only_visible_guest_volumes() {
    use crate::{
        abi::{Errno, tables::nr, types::STATFS64_SIZE},
        arch::Rv,
        syscall::{Ctx, bsd},
    };
    use rax_user_core::supplied_fs::WorkspaceFlavor;

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut process = process(abi);
        let files = process.proc.vfs.files().unwrap().clone();
        let (_, mut thread) = process.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 16384;
        let record = STATFS64_SIZE as u64;
        let mut ctx = Ctx {
            proc: &mut process.proc,
            thread: &mut thread,
            nr: i64::from(nr::GETFSSTAT64),
            pc: ENTRY,
        };
        let getfsstat = |ctx: &mut Ctx<'_>, address, size, flags| {
            bsd::call(ctx, nr::GETFSSTAT64, &[address, size, flags, 0, 0, 0, 0, 0])
        };
        let workspace = files.with_temp_workspace(WorkspaceFlavor::Darwin);
        let tmp_hidden = workspace
            .with_file("/tmp".into(), Arc::from(&b"file"[..]))
            .unwrap();
        let workspace_hidden = tmp_hidden
            .with_file("/var/folders".into(), Arc::from(&b"file"[..]))
            .unwrap();
        for (namespace, scratch_mount) in [
            (files, None),
            (workspace, Some(&b"/tmp\0"[..])),
            (tmp_hidden, Some(&b"/var/folders\0"[..])),
            (workspace_hidden, None),
        ] {
            let count = 1 + u64::from(scratch_mount.is_some());
            ctx.proc.vfs = Vfs::supplied(namespace);
            assert_eq!(getfsstat(&mut ctx, 0, 0, 2), Ok(Rv::one(count)));
            assert_eq!(getfsstat(&mut ctx, 1, record - 1, 2), Ok(Rv::one(0)));
            assert_eq!(getfsstat(&mut ctx, 1, record, 2), Err(Errno::EFAULT));
            ctx.write(buffer + record, &[0xa5]).unwrap();
            assert_eq!(getfsstat(&mut ctx, buffer, record + 1, 2), Ok(Rv::one(1)));
            assert_eq!(ctx.read(buffer + record, 1).unwrap(), [0xa5]);
            assert_eq!(getfsstat(&mut ctx, buffer, u64::MAX, 1), Ok(Rv::one(count)));
            let mounts = std::iter::once(&b"/\0"[..]).chain(scratch_mount);
            for (index, mount) in mounts.enumerate() {
                let entry = buffer + index as u64 * record;
                assert_eq!(ctx.read(entry + 88, mount.len()).unwrap(), mount);
                assert_eq!(ctx.read(entry + 72, 6).unwrap(), b"raxfs\0");
                assert_eq!(ctx.read_u32(entry + 64).unwrap(), [0x1001, 0x1000][index]);
            }
        }
    }
}

#[test]
fn closed_workspace_directory_stat_reports_apfs_size_and_blocks() {
    use crate::{
        abi::{tables::nr, types::STAT64_SIZE},
        io::{O_CREAT, O_RDONLY, O_WRONLY},
        syscall::{Ctx, bsd},
    };
    use rax_user_core::supplied_fs::WorkspaceFlavor;

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut process = process(abi);
        let files = process
            .proc
            .vfs
            .files()
            .unwrap()
            .with_temp_workspace(WorkspaceFlavor::Darwin);
        process.proc.vfs = Vfs::supplied(files);
        let (_, mut thread) = process.proc.threads.pop_first().unwrap();
        let directory = thread.cpu.sp() - 512;
        let child = directory + 64;
        let buffer = child + 64;
        let mut ctx = Ctx {
            proc: &mut process.proc,
            thread: &mut thread,
            nr: i64::from(nr::STAT64),
            pc: ENTRY,
        };
        ctx.write(directory, b"/tmp/dir-stat\0").unwrap();
        ctx.write(child, b"/tmp/dir-stat/data\0").unwrap();

        let call = |ctx: &mut Ctx<'_>, number, args: &[u64]| {
            let mut registers = [0; 8];
            registers[..args.len()].copy_from_slice(args);
            bsd::call(ctx, number, &registers).unwrap().0
        };
        let check = |ctx: &mut Ctx<'_>, number, target, links, size| {
            assert_eq!(call(ctx, number, &[target, buffer]), 0);
            let bytes = ctx.read(buffer, STAT64_SIZE).unwrap();
            assert_eq!(u16::from_le_bytes(bytes[6..8].try_into().unwrap()), links);
            assert_eq!(i64::from_le_bytes(bytes[96..104].try_into().unwrap()), size);
            assert_eq!(i64::from_le_bytes(bytes[104..112].try_into().unwrap()), 0);
        };

        call(&mut ctx, nr::MKDIR, &[directory, 0o700]);
        let fd = call(&mut ctx, nr::OPEN, &[directory, u64::from(O_RDONLY)]);
        check(&mut ctx, nr::STAT64, directory, 2, 64);
        let file = call(
            &mut ctx,
            nr::OPEN,
            &[child, u64::from(O_CREAT | O_WRONLY), 0o600],
        );
        call(&mut ctx, nr::CLOSE, &[file]);
        check(&mut ctx, nr::STAT64, directory, 3, 96);
        check(&mut ctx, nr::FSTAT64, fd, 3, 96);
        call(&mut ctx, nr::UNLINK, &[child]);
        call(&mut ctx, nr::RMDIR, &[directory]);

        call(&mut ctx, nr::MKDIR, &[directory, 0o700]);
        call(&mut ctx, nr::MKDIR, &[child, 0o700]);
        check(&mut ctx, nr::LSTAT64, directory, 3, 96);
        check(&mut ctx, nr::FSTAT64, fd, 2, 64);
    }
}

#[test]
fn closed_workspace_sync_commands_accept_vnodes_and_reject_pipes() {
    use crate::{
        abi::{Errno, tables::nr},
        io::{O_CREAT, O_RDONLY, O_RDWR, O_SEARCH},
        syscall::{
            Ctx, bsd,
            bsd::file::{self, cmd},
        },
    };
    use rax_user_core::supplied_fs::WorkspaceFlavor;

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let files = p
            .proc
            .vfs
            .files()
            .unwrap()
            .with_temp_workspace(WorkspaceFlavor::Darwin);
        p.proc.vfs = Vfs::supplied(files);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let path = thread.cpu.sp() - 512;
        let data = path + 128;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: i64::from(nr::FCNTL),
            pc: ENTRY,
        };
        let mut open = |name: &[u8], flags| {
            ctx.write(path, name).unwrap();
            bsd::call(
                &mut ctx,
                nr::OPEN,
                &[path, u64::from(flags), 0o600, 0, 0, 0, 0, 0],
            )
            .unwrap()
            .0 as i32
        };
        let writable = open(b"/tmp/journal\0", O_CREAT | O_RDWR);
        let readonly = open(b"/tmp/journal\0", O_RDONLY);
        let directory = open(b"/tmp\0", O_RDONLY);
        let search = open(b"/tmp\0", O_SEARCH);
        let resource = open(b"/tmp/journal/..namedfork/rsrc\0", O_CREAT | O_RDWR);
        let pipe_read = file::pipe(&mut ctx).unwrap().0 as i32;
        ctx.write(data, b"data").unwrap();
        assert_eq!(file::write(&mut ctx, writable, data, 4, None).unwrap().0, 4);

        for command in [cmd::F_FULLFSYNC, cmd::F_BARRIERFSYNC] {
            for fd in [writable, readonly, directory, search, resource] {
                assert_eq!(file::fcntl(&mut ctx, fd, command, u64::MAX).unwrap().0, 0);
            }
            for fd in [-1, pipe_read] {
                assert_eq!(file::fcntl(&mut ctx, fd, command, 0), Err(Errno::EBADF));
            }
        }

        assert_eq!(file::lseek(&mut ctx, writable, 0, 1).unwrap().0, 4);
        assert_eq!(
            file::read(&mut ctx, readonly, data + 8, 4, None).unwrap().0,
            4
        );
        assert_eq!(ctx.read(data + 8, 4).unwrap(), b"data");

        file::close(&mut ctx, writable).unwrap();
        assert_eq!(
            file::fcntl(&mut ctx, writable, cmd::F_FULLFSYNC, 0),
            Err(Errno::EBADF)
        );
    }
}

#[test]
fn closed_workspace_preallocation_reserves_blocks_without_changing_eof() {
    use crate::{
        abi::{Errno, tables::nr},
        fd::FileKind,
        io::{O_CREAT, O_RDONLY, O_RDWR},
        syscall::{
            Ctx, bsd,
            bsd::file::{self, cmd},
        },
    };
    use rax_user_core::supplied_fs::WorkspaceFlavor;

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let files = p
            .proc
            .vfs
            .files()
            .unwrap()
            .with_temp_workspace(WorkspaceFlavor::Darwin);
        p.proc.vfs = Vfs::supplied(files);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let path = thread.cpu.sp() - 512;
        let buffer = path + 128;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: i64::from(nr::FCNTL),
            pc: ENTRY,
        };
        ctx.write(path, b"/tmp/preallocate\0").unwrap();
        let mut open = |flags| {
            bsd::call(
                &mut ctx,
                nr::OPEN,
                &[path, u64::from(flags), 0o600, 0, 0, 0, 0, 0],
            )
            .unwrap()
            .0 as i32
        };
        let writable = open(O_CREAT | O_RDWR);
        let readonly = open(O_RDONLY);
        let pipe = file::pipe(&mut ctx).unwrap().0 as i32;
        let call = |ctx: &mut Ctx<'_>, fd, argument| {
            bsd::call(
                ctx,
                nr::FCNTL,
                &[
                    fd as u64,
                    cmd::F_PREALLOCATE as u64,
                    argument,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            )
        };
        let mut request = [0; 32];
        request[..4].copy_from_slice(&4u32.to_le_bytes());
        request[16..24].copy_from_slice(&4096i64.to_le_bytes());
        request[24..].copy_from_slice(&0x123456_i64.to_le_bytes());
        ctx.write(buffer, &request).unwrap();
        assert_eq!(call(&mut ctx, writable, buffer), Err(Errno::EINVAL));
        assert_eq!(ctx.read(buffer, 32).unwrap(), request);
        for fd in [readonly, pipe, -1] {
            assert_eq!(call(&mut ctx, fd, u64::MAX), Err(Errno::EBADF));
        }
        assert_eq!(call(&mut ctx, writable, u64::MAX), Err(Errno::EFAULT));

        request[4..8].copy_from_slice(&3i32.to_le_bytes());
        request[16..24].copy_from_slice(&((16i64 << 20) + 1).to_le_bytes());
        ctx.write(buffer, &request).unwrap();
        let unsupported = if cfg!(target_os = "macos") {
            Errno::ENOSPC
        } else {
            Errno::ENOTSUP
        };
        assert_eq!(call(&mut ctx, writable, buffer), Err(unsupported));
        assert_eq!(ctx.read(buffer + 24, 8).unwrap(), [0; 8]);
        request[16..24].copy_from_slice(&4096i64.to_le_bytes());
        ctx.write(buffer, &request).unwrap();
        if !cfg!(target_os = "macos") {
            assert_eq!(call(&mut ctx, writable, buffer), Err(Errno::ENOTSUP));
            assert_eq!(ctx.read(buffer + 24, 8).unwrap(), [0; 8]);
            continue;
        }

        let capacity = |ctx: &Ctx<'_>| {
            ctx.proc
                .vfs
                .files()
                .unwrap()
                .workspace_capacity()
                .unwrap()
                .bytes_available
        };
        let initial = capacity(&ctx);
        file::lseek(&mut ctx, writable, 7, 0).unwrap();
        assert_eq!(call(&mut ctx, writable, buffer).unwrap().0, 0);
        assert_eq!(ctx.read(buffer + 24, 8).unwrap(), 4096i64.to_le_bytes());
        assert_eq!(file::lseek(&mut ctx, writable, 0, 1).unwrap().0, 7);
        assert_eq!(capacity(&ctx), initial - 4096);
        let opened = ctx.proc.fds.file(readonly).unwrap();
        let FileKind::Embedded(object) = &opened.kind else {
            panic!("private workspace descriptor expected");
        };
        let info = object.stat().unwrap();
        assert_eq!((info.size, info.blocks), (0, 8));
        file::ftruncate(&mut ctx, writable, 4096).unwrap();
        assert_eq!(capacity(&ctx), initial - 4096);
        file::ftruncate(&mut ctx, writable, 0).unwrap();
        assert_eq!(
            (object.stat().unwrap().size, object.stat().unwrap().blocks),
            (0, 0)
        );
        assert_eq!(capacity(&ctx), initial);
    }
}

#[test]
fn closed_workspace_resource_preallocation_survives_descriptor_reopen() {
    use crate::{
        abi::{Errno, tables::nr},
        fd::FileKind,
        io::{O_CREAT, O_RDONLY, O_RDWR},
        syscall::{Ctx, bsd, bsd::file},
    };
    use rax_user_core::supplied_fs::WorkspaceFlavor;

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let files = p
            .proc
            .vfs
            .files()
            .unwrap()
            .with_temp_workspace(WorkspaceFlavor::Darwin);
        p.proc.vfs = Vfs::supplied(files);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let path = thread.cpu.sp() - 512;
        let fork_path = path + 64;
        let buffer = path + 128;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: i64::from(nr::FCNTL),
            pc: ENTRY,
        };
        ctx.write(path, b"/tmp/reserved-fork\0").unwrap();
        ctx.write(fork_path, b"/tmp/reserved-fork/..namedfork/rsrc\0")
            .unwrap();
        let open = |ctx: &mut Ctx<'_>, path, flags| {
            bsd::call(
                ctx,
                nr::OPEN,
                &[path, u64::from(flags), 0o600, 0, 0, 0, 0, 0],
            )
            .unwrap()
            .0 as i32
        };
        let data = open(&mut ctx, path, O_CREAT | O_RDWR);
        let fork = open(&mut ctx, fork_path, O_CREAT | O_RDWR);
        let readonly = open(&mut ctx, fork_path, O_RDONLY);
        let call = |ctx: &mut Ctx<'_>, fd: i32, pointer| {
            bsd::call(
                ctx,
                nr::FCNTL,
                &[
                    fd as u64,
                    file::cmd::F_PREALLOCATE as u64,
                    pointer,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            )
        };
        assert_eq!(call(&mut ctx, readonly, u64::MAX), Err(Errno::EBADF));
        assert_eq!(call(&mut ctx, fork, u64::MAX), Err(Errno::EFAULT));
        let mut request = [0; 32];
        request[..4].copy_from_slice(&4u32.to_le_bytes());
        request[4..8].copy_from_slice(&3i32.to_le_bytes());
        request[16..24].copy_from_slice(&4097i64.to_le_bytes());
        request[24..].copy_from_slice(&0x123456_i64.to_le_bytes());
        ctx.write(buffer, &request).unwrap();
        if !cfg!(target_os = "macos") {
            assert_eq!(call(&mut ctx, fork, buffer), Err(Errno::ENOTSUP));
            assert_eq!(ctx.read(buffer + 24, 8).unwrap(), [0; 8]);
            continue;
        }
        let capacity = |ctx: &Ctx<'_>| {
            ctx.proc
                .vfs
                .files()
                .unwrap()
                .workspace_capacity()
                .unwrap()
                .bytes_available
        };
        let stats = |ctx: &Ctx<'_>, fd| {
            let file = ctx.proc.fds.file(fd).unwrap();
            let FileKind::Embedded(object) = &file.kind else {
                panic!("private workspace descriptor expected");
            };
            let stat = object.stat().unwrap();
            (stat.size, stat.blocks)
        };
        let before = capacity(&ctx);
        file::lseek(&mut ctx, fork, 7, 0).unwrap();
        assert_eq!(call(&mut ctx, fork, buffer).unwrap().0, 0);
        assert_eq!(ctx.read(buffer + 24, 8).unwrap(), 4097i64.to_le_bytes());
        assert_eq!(file::lseek(&mut ctx, fork, 0, 1).unwrap().0, 7);
        assert_eq!(stats(&ctx, fork), (0, 16));
        assert_eq!(stats(&ctx, data), (0, 0));
        assert_eq!(capacity(&ctx), before - 8192);

        file::close(&mut ctx, readonly).unwrap();
        file::close(&mut ctx, fork).unwrap();
        let fork = open(&mut ctx, fork_path, O_RDWR);
        assert_eq!(stats(&ctx, fork), (0, 16));
        ctx.write(buffer, b"fork").unwrap();
        assert_eq!(file::write(&mut ctx, fork, buffer, 4, None).unwrap().0, 4);
        assert_eq!(
            file::read(&mut ctx, fork, buffer + 16, 4, Some(0))
                .unwrap()
                .0,
            4
        );
        assert_eq!(ctx.read(buffer + 16, 4).unwrap(), b"fork");
        assert_eq!(capacity(&ctx), before - 8192);
        file::ftruncate(&mut ctx, fork, 1).unwrap();
        assert_eq!(stats(&ctx, fork), (1, 8));
        assert_eq!(capacity(&ctx), before - 1);
    }
}

#[test]
fn closed_workspace_shared_mappings_follow_darwin_guest_pages() {
    use crate::{
        abi::{Errno, tables::nr},
        io::{O_CREAT, O_RDONLY, O_RDWR, O_WRONLY},
        memory,
        syscall::{Ctx, bsd, bsd::file, mem},
    };
    use rax_user_core::supplied_fs::WorkspaceFlavor;

    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        let files = p
            .proc
            .vfs
            .files()
            .unwrap()
            .with_temp_workspace(WorkspaceFlavor::Darwin);
        p.proc.vfs = Vfs::supplied(files);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let name = thread.cpu.sp() - 512;
        let byte = name + 64;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: i64::from(nr::MMAP),
            pc: ENTRY,
        };
        ctx.write(name, b"/tmp/mapped\0").unwrap();
        let mut open = |flags: u32| {
            bsd::call(
                &mut ctx,
                nr::OPEN,
                &[name, u64::from(flags), 0o600, 0, 0, 0, 0, 0],
            )
            .unwrap()
            .0 as i32
        };
        let writer = open(O_RDWR | O_CREAT);
        let reader = open(O_RDONLY);
        let write_only = open(O_WRONLY);
        let page = ctx.proc.vm.page;
        file::ftruncate(&mut ctx, writer, (2 * page) as i64).unwrap();
        let rw = memory::VM_PROT_READ | memory::VM_PROT_WRITE;
        let shared = mem::MAP_SHARED | mem::MAP_UNIX03;

        assert_eq!(
            mem::mmap(&mut ctx, 0, page, rw, shared, reader, 0),
            Err(Errno::EACCES)
        );
        assert_eq!(
            mem::mmap(
                &mut ctx,
                0,
                page,
                memory::VM_PROT_READ,
                shared,
                write_only,
                0
            ),
            Err(Errno::EACCES)
        );
        let alias = mem::mmap(
            &mut ctx,
            0,
            2 * page,
            memory::VM_PROT_READ,
            shared,
            reader,
            0,
        )
        .unwrap()
        .0;
        let mapping = mem::mmap(
            &mut ctx,
            0,
            2 * page,
            memory::VM_PROT_READ,
            shared,
            writer,
            0,
        )
        .unwrap()
        .0;
        assert_eq!(mem::mprotect(&mut ctx, alias, page, rw), Err(Errno::EACCES));
        mem::mprotect(&mut ctx, mapping, 2 * page, rw).unwrap();

        let child = ctx.proc.space.process_snapshot().unwrap();
        ctx.write(mapping, b"a").unwrap();
        assert_eq!(ctx.read(alias, 1).unwrap(), b"a");
        assert_eq!(file::read(&mut ctx, reader, byte, 1, Some(0)).unwrap().0, 1);
        assert_eq!(ctx.read(byte, 1).unwrap(), b"a");
        ctx.write(byte, b"b").unwrap();
        assert_eq!(
            file::write(&mut ctx, writer, byte, 1, Some(1)).unwrap().0,
            1
        );
        assert_eq!(ctx.read(mapping, 2).unwrap(), b"ab");

        ctx.write(mapping + page - 1, b"c").unwrap();
        child.write(mapping + page, b"d").unwrap();
        assert_eq!(ctx.read(alias + page, 1).unwrap(), b"d");
        file::ftruncate(&mut ctx, writer, 2).unwrap();
        assert_eq!(ctx.read(alias + page - 1, 1).unwrap(), [0]);
        assert_eq!(ctx.read(mapping + page, 1), Err(Errno::EFAULT));
        assert!(child.read(mapping + page, &mut [0]).is_err());
        file::ftruncate(&mut ctx, writer, (2 * page) as i64).unwrap();
        assert_eq!(ctx.read(mapping + page, 1).unwrap(), [0]);

        bsd::call(&mut ctx, nr::UNLINK, &[name, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        for fd in [writer, reader, write_only] {
            file::close(&mut ctx, fd).unwrap();
        }
        ctx.write(mapping, b"e").unwrap();
        assert_eq!(ctx.read(alias, 2).unwrap(), b"eb");
        let mut retained = [0; 2];
        child.read(mapping, &mut retained).unwrap();
        assert_eq!(&retained, b"eb");
    }
}

#[test]
fn selected_runtime_metadata_controls_do_not_admit_copied_files_or_bad_buffers() {
    use crate::{
        abi::Errno,
        arch::Rv,
        fd::OpenFile,
        syscall::{
            Ctx,
            bsd::file::{self, cmd},
        },
    };
    for selected in [false, true] {
        let fixture = rax_user_core::test_support::backing::TestFile::new(b"runtime", 7);
        let files = if selected {
            rax_user_core::supplied_fs::Files::default()
                .with_host_file("/runtime".into(), &fixture.path)
                .unwrap()
        } else {
            rax_user_core::supplied_fs::Files::default()
                .with_file("/runtime".into(), Arc::from(&b"runtime"[..]))
                .unwrap()
        };
        let mut process = process(DarwinAbi::Arm64);
        let (_, mut thread) = process.proc.threads.pop_first().unwrap();
        let buffer = thread.cpu.sp() - 256;
        let mut ctx = Ctx {
            proc: &mut process.proc,
            thread: &mut thread,
            nr: 92,
            pc: ENTRY,
        };
        let (path, entry) = files.lookup("/runtime").unwrap();
        let fd = ctx
            .proc
            .fds
            .install(Arc::new(OpenFile::supplied(path, entry)), false, 0, 256)
            .unwrap();
        ctx.write(buffer, &[0; 32]).unwrap();
        assert_eq!(
            file::fcntl(&mut ctx, fd, cmd::F_CHECK_LV, buffer),
            if selected {
                Ok(Rv::one(0))
            } else {
                Err(Errno::ENOTSUP)
            }
        );
        assert_eq!(
            file::fcntl(&mut ctx, fd, cmd::F_CHECK_LV, 0),
            if selected {
                Err(Errno::EFAULT)
            } else {
                Err(Errno::ENOTSUP)
            }
        );
        assert_eq!(
            file::fcntl(&mut ctx, fd, cmd::F_ADDFILESIGS_RETURN, 0),
            if selected && cfg!(unix) {
                Err(Errno::EFAULT)
            } else {
                Err(Errno::ENOTSUP)
            }
        );
        assert!(!ctx.proc.config.host_services);
        assert!(ctx.proc.fds.file(fd).unwrap().host_fd().is_none());
    }
}

#[test]
fn isolated_bridge_denies_guest_forwarding_and_releases_consumed_rights() {
    use crate::{
        bridge,
        mach::{
            ipc::disp,
            kr,
            msg::{Message, Sender, bits},
        },
    };
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process(abi);
        p.proc.bridge = bridge::Bridge::isolated();
        assert!(bridge::io_main(&mut p.proc).is_none());
        bridge::pump(&mut p.proc);
        assert!(p.proc.bridge.fd().is_none());
        let port = Port::new(KObject::None);
        let message = || {
            port.state.lock().unwrap().srights += 1;
            Message {
                bits: bits::set(disp::MOVE_SEND, 0, 0, 0),
                dest: Right::Send(port.clone()),
                reply: None,
                voucher: None,
                voucher_name: 0,
                id: 123,
                body: Vec::new(),
                items: Vec::new(),
                sender: Sender::KERNEL,
                aux: Vec::new(),
            }
        };
        assert_eq!(
            bridge::send(&mut p.proc, message(), Some(0), 0),
            Err(kr::MACH_SEND_INVALID_DEST)
        );
        assert_eq!(port.state.lock().unwrap().srights, 0);
        bridge::forward(&mut p.proc, message());
        assert_eq!(port.state.lock().unwrap().srights, 0);
        assert!(!p.proc.bridge.allows_host_services());
    }
}
