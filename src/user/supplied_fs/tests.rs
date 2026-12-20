use super::*;

#[test]
fn linux_shared_memory_files_belong_to_one_guest_family() {
    let files = Files::default()
        .with_device(Device::Null)
        .unwrap()
        .with_temp_workspace(WorkspaceFlavor::Linux);
    let path = "/dev/shm/test";
    let (_, root) = files.lookup("/dev/shm").unwrap();
    assert!(root.is_linux_shared_memory());
    assert_eq!(root.workspace_mode(), Some(0o1777));
    let (_, created) = files
        .create_workspace_file(path, 0o600, (1000, 1000), &[], true)
        .unwrap();
    assert!(created.is_linux_shared_memory());
    assert_eq!(files.clone().lookup(path).unwrap().1.ino, created.ino);
    assert!(matches!(
        files.fresh_session().lookup(path),
        Err(Error::NotFound)
    ));

    let supplied = Files::default()
        .with_file("/dev/shm".into(), Arc::from(b"caller file".as_slice()))
        .unwrap()
        .with_temp_workspace(WorkspaceFlavor::Linux);
    assert_eq!(supplied.read("/dev/shm").unwrap().as_ref(), b"caller file");
    assert!(matches!(supplied.lookup(path), Err(Error::NotDirectory)));
}

#[test]
fn darwin_user_directories_are_private_and_reset_with_the_workspace() {
    const USER: &str = "/var/folders/zz/zyxvpxvq6csfxvn_n00003x00000z8";
    let files = Files::default().with_temp_workspace(WorkspaceFlavor::Darwin);
    let names = |path| {
        files
            .children(path)
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>()
    };
    assert_eq!(names("/"), ["tmp", "var"]);
    assert_eq!(names("/var"), ["folders"]);
    assert_eq!(names(USER), ["0", "C", "T"]);
    assert_eq!(files.workspace_mount(), Some("/tmp"));

    for (name, mode) in [("0", 0o755), ("C", 0o700), ("T", 0o700)] {
        let path = format!("{USER}/{name}");
        let (_, entry) = files.lookup(&path).unwrap();
        assert_eq!(entry.workspace_owner(), Some(DARWIN_GUEST_OWNER));
        assert_eq!(entry.workspace_mode(), Some(mode));
        let item = format!("{path}/payload");
        assert!(matches!(
            files.create_workspace_file(&item, 0o600, (2000, 2000), &[], true),
            Err(Error::AccessDenied)
        ));
        let (path, entry) = files
            .create_workspace_file(&item, 0o600, DARWIN_GUEST_OWNER, &[], true)
            .unwrap();
        assert_eq!(path, item);
        assert_eq!(entry.workspace_file().unwrap().path().unwrap(), item);
        assert!(matches!(
            files.fresh_session().lookup(&item),
            Err(Error::NotFound)
        ));
    }
    assert_ne!(
        files.lookup("/tmp").unwrap().1.ino,
        files.lookup(USER).unwrap().1.ino
    );
    assert_eq!(
        files.lookup(&format!("{USER}/T/../../..")).unwrap().0,
        "/var/folders"
    );
    assert!(matches!(
        files.remove_workspace_directory("/var/folders", DARWIN_GUEST_OWNER, &[]),
        Err(Error::ReadOnly)
    ));

    let files = Files::default()
        .with_file("/tmp".into(), Arc::from(b"caller override".as_slice()))
        .unwrap()
        .with_temp_workspace(WorkspaceFlavor::Darwin);
    assert_eq!(files.workspace_mount(), Some("/var/folders"));
    let files = Files::default()
        .with_file("/var".into(), Arc::from(b"caller override".as_slice()))
        .unwrap()
        .with_temp_workspace(WorkspaceFlavor::Darwin);
    assert!(matches!(files.lookup(USER), Err(Error::NotDirectory)));

    let mounted = test_backing::TestFile::new(b"caller fixture", 14);
    let files = Files::default()
        .with_host_roots(BTreeMap::from([(
            "/var/folders".into(),
            mounted.dir.clone(),
        )]))
        .unwrap()
        .with_temp_workspace(WorkspaceFlavor::Darwin);
    assert!(matches!(files.lookup(USER), Err(Error::NotFound)));

    let linux = Files::default().with_temp_workspace(WorkspaceFlavor::Linux);
    assert!(matches!(linux.lookup("/var"), Err(Error::NotFound)));
}

#[test]
fn darwin_descriptor_names_use_only_the_default_guest_directory() {
    let files = Files::default().with_darwin_descriptor_names().unwrap();
    let files = files
        .with_file("/dev/extra".into(), Arc::from(b"extra".as_slice()))
        .unwrap();
    let find =
        |files: &Files, path, policy| files.darwin_descriptor_number(path, policy, (0, 0), None);
    assert_eq!(
        files
            .lookup_with_follow("/dev/stdin", false)
            .unwrap()
            .1
            .link_target(),
        Some(b"fd/0".as_slice())
    );
    assert_eq!(find(&files, "/dev/stdin", LinkPolicy::Follow), Some(0));
    assert_eq!(find(&files, "/dev/stdout", LinkPolicy::Follow), Some(1));
    assert_eq!(find(&files, "/dev/stderr", LinkPolicy::Follow), Some(2));
    assert_eq!(find(&files, "/dev/fd/02", LinkPolicy::Follow), Some(2));
    assert_eq!(find(&files, "/dev/stdin", LinkPolicy::NoFollowLast), None);
    assert_eq!(find(&files, "/dev/stdin", LinkPolicy::NoFollowAny), None);
    for path in [
        "/dev/fd/../0",
        "/dev/fd/-1",
        "/dev/fd/2147483648",
        "/dev/fd/0/0",
    ] {
        assert_eq!(find(&files, path, LinkPolicy::Follow), None, "{path}");
    }
    let supplied = Files::new(BTreeMap::from([
        ("/dev/stdin".into(), Arc::from(b"stdin fixture".as_slice())),
        ("/dev/fd/7".into(), Arc::from(b"fd fixture".as_slice())),
    ]))
    .unwrap()
    .with_darwin_descriptor_names()
    .unwrap();
    assert_eq!(
        supplied.read("/dev/stdin").unwrap().as_ref(),
        b"stdin fixture"
    );
    assert_eq!(supplied.read("/dev/fd/7").unwrap().as_ref(), b"fd fixture");
    assert_eq!(find(&supplied, "/dev/fd/7", LinkPolicy::Follow), None);
    assert_eq!(find(&supplied, "/dev/fd/0", LinkPolicy::Follow), None);
}

#[test]
fn workspace_symlinks_preserve_the_supplied_namespace_permissions() {
    let files = Files::new(BTreeMap::from([(
        "/selected/readable".into(),
        Arc::from(b"caller bytes".as_slice()),
    )]))
    .unwrap()
    .with_temp_workspace(WorkspaceFlavor::Linux);
    let owner = (1000, 1000);
    files
        .create_workspace_symlink(
            "/tmp/readable",
            b"../selected/readable".to_vec(),
            0o077,
            owner,
            &[],
        )
        .unwrap();
    assert_eq!(
        files.read("/tmp/readable").unwrap().as_ref(),
        b"caller bytes"
    );
    assert_eq!(
        files.unlink_workspace_file("/selected/readable", owner, &[]),
        Err(Error::ReadOnly)
    );
    files
        .create_workspace_symlink(
            "/tmp/outside",
            b"../selected/new".to_vec(),
            0o077,
            owner,
            &[],
        )
        .unwrap();
    let target = files
        .workspace_create_path("/tmp/outside", owner, &[])
        .unwrap();
    assert_eq!(target, "/selected/new");
    assert!(matches!(
        files.create_workspace_file(&target, 0o600, owner, &[], false),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(files.lookup(&target), Err(Error::NotFound)));
    files
        .unlink_workspace_file("/tmp/readable", owner, &[])
        .unwrap();
    assert_eq!(
        files.read("/selected/readable").unwrap().as_ref(),
        b"caller bytes"
    );
}

#[test]
fn native_workspace_preserves_supplied_names_and_starts_each_session_empty() {
    let inputs = Files::new(BTreeMap::from([(
        "/tmp/owned".into(),
        Arc::from(&b"caller bytes"[..]),
    )]))
    .unwrap()
    .with_temp_workspace(WorkspaceFlavor::Linux);
    let first = inputs.fresh_session();
    let second = inputs.fresh_session();
    assert_eq!(
        first.lookup("/tmp").unwrap().1.workspace_mode(),
        Some(0o1777)
    );
    assert!(matches!(
        first.create_workspace_file("/tmp/owned", 0o600, (0, 0), &[], true),
        Err(Error::Exists)
    ));
    assert!(matches!(
        first.unlink_workspace_file("/tmp/owned", (0, 0), &[]),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(
        first.create_workspace_file("/outside", 0o600, (0, 0), &[], true),
        Err(Error::ReadOnly)
    ));
    let (_, entry) = first
        .create_workspace_file("/tmp/created", 0o600, (0, 0), &[], true)
        .unwrap();
    entry
        .workspace_file()
        .unwrap()
        .write(None, b"guest bytes")
        .unwrap();
    assert_eq!(first.read("/tmp/created").unwrap().as_ref(), b"guest bytes");
    assert!(matches!(
        second.lookup("/tmp/created"),
        Err(Error::NotFound)
    ));
    assert!(matches!(
        inputs.lookup("/tmp/created"),
        Err(Error::NotFound)
    ));
    assert_eq!(first.read("/tmp/owned").unwrap().as_ref(), b"caller bytes");
    assert_eq!(
        first
            .children("/tmp")
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["created", "owned"]
    );
}

#[test]
fn native_workspace_creates_named_subdirectories_with_guest_ownership() {
    let files = Files::default().with_temp_workspace(WorkspaceFlavor::Linux);
    let group = "/tmp/group";
    let child = "/tmp/group/child";
    let file = "/tmp/group/child/data";
    let workspace = files.workspace.as_ref().unwrap();
    workspace
        .create_directory("group".to_owned(), 0o2770, (40, 50), &workspace.root)
        .unwrap();
    assert!(matches!(
        files.create_workspace_directory(child, 0o700, (41, 51), &[]),
        Err(Error::AccessDenied)
    ));
    files
        .create_workspace_directory(child, 0o700, (41, 51), &[50])
        .unwrap();
    let metadata = files.lookup(child).unwrap().1;
    assert!(metadata.is_dir());
    assert_eq!(metadata.workspace_mode(), Some(0o2700));
    assert_eq!(metadata.workspace_owner(), Some((41, 50)));
    assert!(matches!(
        files.create_workspace_directory(child, 0o700, (41, 51), &[50]),
        Err(Error::Exists)
    ));
    assert!(matches!(
        files.create_workspace_file(file, 0o600, (41, 51), &[], true),
        Err(Error::AccessDenied)
    ));
    let (path, entry) = files
        .create_workspace_file(file, 0o600, (41, 51), &[50], true)
        .unwrap();
    assert_eq!(path, file);
    assert_eq!(entry.workspace_owner(), Some((41, 50)));
    let group_nodes = files.children(group).unwrap();
    assert_eq!(group_nodes.len(), 1);
    assert_eq!(group_nodes[0].0, "child");
    assert_eq!(files.children(child).unwrap().len(), 1);
    assert!(matches!(
        files.lookup_for_guest(file, LinkPolicy::Follow, (41, 51), &[]),
        Err(Error::AccessDenied)
    ));
    files.unlink_workspace_file(file, (41, 51), &[50]).unwrap();
    assert!(files.children(child).unwrap().is_empty());
    assert!(matches!(
        files.create_workspace_directory("/separate", 0o700, (41, 51), &[]),
        Err(Error::ReadOnly)
    ));
}

#[test]
fn native_workspace_removes_only_empty_owned_directories() {
    let files = Files::new(BTreeMap::from([(
        "/tmp/supplied/retained".to_owned(),
        Arc::from(&b"input"[..]),
    )]))
    .unwrap()
    .with_temp_workspace(WorkspaceFlavor::Linux);
    let owner = (51, 52);
    let name = "/tmp/removed";
    files
        .create_workspace_directory(name, 0o755, owner, &[])
        .unwrap();
    let before = files.lookup(name).unwrap().1;
    files
        .create_workspace_directory("/tmp/removed/nested", 0o700, owner, &[])
        .unwrap();
    assert_eq!(
        before
            .workspace_directory()
            .unwrap()
            .link_count(WorkspaceFlavor::Linux),
        3
    );
    assert_eq!(
        files.remove_workspace_directory(name, owner, &[]),
        Err(Error::NotEmpty)
    );
    assert_eq!(
        files.remove_workspace_directory("/tmp/supplied", owner, &[]),
        Err(Error::ReadOnly)
    );
    assert_eq!(
        files.remove_workspace_directory(name, (100, 0), &[]),
        Err(Error::PermissionDenied)
    );
    files
        .remove_workspace_directory("/tmp/removed/nested", owner, &[])
        .unwrap();
    files.remove_workspace_directory(name, owner, &[]).unwrap();
    assert_eq!(
        before
            .workspace_directory()
            .unwrap()
            .link_count(WorkspaceFlavor::Linux),
        0
    );
    assert!(files.directory_entries(name, &before).unwrap().is_empty());
    files
        .create_workspace_directory(name, 0o700, owner, &[])
        .unwrap();
    assert_ne!(files.lookup(name).unwrap().1.ino, before.ino);
    assert!(matches!(
        relative_workspace_path(name, before.workspace_directory(), "new-child", owner, &[]),
        Err(Error::NotFound)
    ));
}

#[test]
fn native_darwin_workspace_inherits_parent_group() {
    let files = Files::default().with_temp_workspace(WorkspaceFlavor::Darwin);
    files
        .create_workspace_directory("/tmp/private", 0o7777, (41, 51), &[])
        .unwrap();
    let dir = files.lookup("/tmp/private").unwrap().1;
    assert_eq!(dir.workspace_mode(), Some(0o777));
    assert_eq!(dir.workspace_owner(), Some((41, 0)));
    let (_, file) = files
        .create_workspace_file("/tmp/private/data", 0o600, (41, 51), &[], true)
        .unwrap();
    assert_eq!(file.workspace_owner(), Some((41, 0)));
    assert!(matches!(
        files.create_workspace_directory("/tmp/private/data/", 0o700, (41, 51), &[]),
        Err(Error::NotDirectory)
    ));
}

fn files() -> Files {
    Files::new(BTreeMap::from([
        ("/bin/prog".into(), Arc::from(&b"program"[..])),
        ("/lib/libc.so".into(), Arc::from(&b"library"[..])),
        ("/LIB".into(), Arc::from(&b"case"[..])),
        ("/unicode/\u{3bb}".into(), Arc::from(&b"utf8"[..])),
    ]))
    .unwrap()
}
#[test]
fn selected_roots_are_lazy_read_only_and_preserved_by_extensions() {
    let fixture = super::test_backing::TestFile::new(b"host-library", 12);
    let files = Files::default()
        .with_host_roots(BTreeMap::from([("/usr/lib".into(), fixture.dir.clone())]))
        .unwrap();
    // A file created after root selection is discoverable on demand.
    std::fs::write(fixture.dir.join("later"), b"late").unwrap();
    assert_eq!(&*files.read("/usr/lib/later").unwrap(), b"late");
    let entry = files.lookup("/usr/lib/backing").unwrap().1;
    assert!(matches!(entry.kind, Kind::Backed(_)));
    assert_eq!(&*entry.bytes().unwrap(), b"host-library");
    assert!(matches!(
        files.lookup("/usr/lib/BACKING"),
        Err(Error::NotFound)
    ));
    for name in ["/usr/lib/..\\backing", "/usr/lib/C:backing"] {
        assert!(matches!(files.lookup(name), Err(Error::NotFound)));
    }
    assert!(matches!(files.lookup("/etc/hosts"), Err(Error::NotFound)));
    assert!(matches!(
        files.lookup("/usr/libextra/backing"),
        Err(Error::NotFound)
    ));
    let extended = files
        .with_file("/usr/lib/backing".into(), Arc::from(&b"override"[..]))
        .unwrap()
        .with_file("/program".into(), Arc::from(&b"program"[..]))
        .unwrap();
    assert_eq!(&*extended.read("/usr/lib/backing").unwrap(), b"override");
    assert_eq!(&*files.read("/usr/lib/backing").unwrap(), b"host-library");
    assert_eq!(&*extended.read("/usr/lib/later").unwrap(), b"late");
    assert_eq!(
        extended
            .children("/usr/lib")
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["backing", "later"]
    );
    let nested = fixture.dir.join("subdir");
    std::fs::create_dir(&nested).unwrap();
    std::fs::write(nested.join("library"), b"nested").unwrap();
    assert_eq!(&*files.read("/usr/lib/subdir/library").unwrap(), b"nested");
    assert!(matches!(
        files.lookup("/usr/lib/SUBDIR/library"),
        Err(Error::NotFound)
    ));
    assert!(files.with_host_roots(BTreeMap::new()).is_err());
    assert!(
        Files::default()
            .with_host_roots(BTreeMap::from([("/".into(), fixture.dir.clone())]))
            .is_err()
    );
    assert!(
        Files::default()
            .with_host_roots(BTreeMap::from([("/lib".into(), fixture.path.clone())]))
            .is_err()
    );
    assert!(files.with_file("/usr".into(), Arc::from([])).is_err());
}

#[test]
fn selected_root_aliases_share_backing_but_keep_guest_inodes() {
    let fixture = super::test_backing::TestFile::new(b"same bytes", 10);
    let alias = fixture.dir.join("alias");
    std::fs::hard_link(&fixture.path, &alias).unwrap();
    std::fs::write(fixture.dir.join("separate"), b"same bytes").unwrap();
    let files = Files::default()
        .with_host_roots(BTreeMap::from([("/lib".into(), fixture.dir.clone())]))
        .unwrap();

    let original = files.lookup("/lib/backing").unwrap().1;
    let alias = files.lookup("/lib/alias").unwrap().1;
    let separate = files.lookup("/lib/separate").unwrap().1;
    assert_ne!(original.ino, alias.ino);
    assert_ne!(original.ino, separate.ino);
    let (Kind::Backed(original), Kind::Backed(alias), Kind::Backed(separate)) =
        (original.kind, alias.kind, separate.kind)
    else {
        panic!("mounted files should have read-only backing");
    };
    assert!(Arc::ptr_eq(&original, &alias));
    assert!(!Arc::ptr_eq(&original, &separate));
}

#[cfg(target_os = "linux")]
#[test]
fn selected_roots_keep_linux_search_only_directories_readable() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = super::test_backing::TestFile::new(b"allowed", 7);
    let nested = fixture.dir.join("subdir");
    std::fs::create_dir(&nested).unwrap();
    std::fs::write(nested.join("library"), b"known").unwrap();
    let files = Files::default()
        .with_host_roots(BTreeMap::from([("/lib".into(), fixture.dir.clone())]))
        .unwrap();
    std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o100)).unwrap();
    let result = files.read("/lib/subdir/library");
    std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(&*result.unwrap(), b"known");
}

#[cfg(unix)]
#[test]
fn selected_roots_reject_symlink_escape_and_nonregular_backing() {
    use std::os::unix::fs::symlink;
    let fixture = super::test_backing::TestFile::new(b"allowed", 7);
    let outside = super::test_backing::TestFile::new(b"outside", 7);
    symlink(&outside.path, fixture.dir.join("escape")).unwrap();
    symlink(&fixture.path, fixture.dir.join("alias")).unwrap();
    let fifo = fixture.dir.join("fifo");
    let name = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    let files = Files::default()
        .with_host_roots(BTreeMap::from([("/lib".into(), fixture.dir.clone())]))
        .unwrap();
    assert_eq!(&*files.read("/lib/alias").unwrap(), b"allowed");
    assert!(matches!(files.lookup("/lib/escape"), Err(Error::NotFound)));
    assert!(matches!(files.lookup("/lib/fifo"), Err(Error::NotFound)));
    assert_eq!(
        files
            .children("/lib")
            .unwrap()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<Vec<_>>(),
        ["alias", "backing"]
    );
    let both = Files::default()
        .with_host_roots(BTreeMap::from([
            ("/lib".into(), fixture.dir.clone()),
            ("/other".into(), outside.dir.clone()),
        ]))
        .unwrap();
    assert_eq!(&*both.read("/lib/escape").unwrap(), b"outside");
    let installed = Files::default()
        .with_linux_library_roots(
            BTreeMap::from([("/lib".into(), fixture.dir.clone())]),
            None,
            &[],
            &[],
        )
        .unwrap();
    assert!(
        installed
            .lookup_with_follow("/lib/alias", false)
            .unwrap()
            .1
            .link_target()
            .is_some()
    );
    assert!(matches!(
        installed.lookup_with_follow("/lib/ALIAS", false),
        Err(Error::NotFound)
    ));
}
#[test]
fn selected_backing_is_demand_read_and_survives_namespace_extension() {
    let fixture = super::test_backing::TestFile::new(b"native-runtime", (64 << 20) + 1);
    let files = Files::default()
        .with_host_file("/cache".into(), &fixture.path)
        .unwrap();
    let entry = files.lookup("/cache").unwrap().1;
    assert_eq!(entry.len(), (64 << 20) + 1);
    assert!(matches!(entry.bytes(), Err(Error::TooLarge)));
    let source = entry.source().unwrap();
    let mut out = [0xaa; 14];
    assert_eq!(source.read_at(0, &mut out).unwrap(), 14);
    assert_eq!(&out, b"native-runtime");
    assert_eq!(source.identity().ino, entry.ino);
    assert_eq!(source.identity().dev, 0x524158);
    assert_eq!(source.read_at(entry.len(), &mut out).unwrap(), 0);
    assert!(source.read_at(u64::MAX, &mut out).is_err());
    let next = files
        .clone()
        .with_file("/program".into(), Arc::from(&b"program"[..]))
        .unwrap();
    drop(files);
    assert!(matches!(
        next.lookup("/cache").unwrap().1.kind,
        Kind::Backed(_)
    ));
    let source = next.lookup("/cache").unwrap().1.source().unwrap();
    assert_eq!(source.read_at(0, &mut out).unwrap(), 14);
    assert_eq!(&out, b"native-runtime");
    assert!(matches!(
        next.lookup("/host/not-selected"),
        Err(Error::NotFound)
    ));
    assert!(matches!(
        next.with_host_file("/cache".into(), &fixture.path)
            .unwrap_err()
            .get_ref()
            .unwrap()
            .downcast_ref::<Error>(),
        Some(Error::Exists)
    ));
}

#[test]
fn selected_file_images_are_bounded_and_only_regular_files_are_admitted() {
    let fixture = super::test_backing::TestFile::new(b"image", 5);
    let files = Files::default()
        .with_host_file("/dyld".into(), &fixture.path)
        .unwrap();
    assert_eq!(&*files.read("/dyld").unwrap(), b"image");
    assert!(
        Files::default()
            .with_host_file("/directory".into(), &fixture.dir)
            .is_err()
    );
    assert!(
        Files::default()
            .with_host_file("relative".into(), &fixture.path)
            .is_err()
    );
    assert!(
        Files::default()
            .with_host_file("/missing".into(), &fixture.dir.join("missing"))
            .is_err()
    );
    let source = files.lookup("/dyld").unwrap().1.source().unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&fixture.path)
        .unwrap()
        .set_len(2)
        .unwrap();
    assert_eq!(source.len(), 2); // Explicit live-backing boundary.
    assert_eq!(&*files.read("/dyld").unwrap(), b"im");
}

#[test]
fn supplied_lookup_is_posix_case_sensitive_and_never_normalizes_host_paths() {
    let files = files();
    assert_eq!(&*files.read("//bin/./prog").unwrap(), b"program");
    assert_eq!(&*files.read("/lib/../LIB").unwrap(), b"case");
    assert_eq!(&*files.read("/unicode/\u{3bb}").unwrap(), b"utf8");
    assert!(matches!(files.read("/Lib"), Err(Error::NotFound)));
    assert!(matches!(
        files.read("C:\\bin\\prog"),
        Err(Error::InvalidPath)
    ));
    assert!(files.lookup("/../../").unwrap().1.is_dir());
    assert_eq!(
        files
            .children("/")
            .unwrap()
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>(),
        ["LIB", "bin", "lib", "unicode"]
    );
}
#[test]
fn components_must_exist_and_be_directories_before_dot_dot() {
    let files = files();
    for path in ["/bin/prog/", "/bin/prog/.", "/bin/prog/../prog", "/LIB/lib"] {
        assert!(
            matches!(files.lookup(path), Err(Error::NotDirectory)),
            "{path}"
        );
    }
    assert!(matches!(
        files.lookup("/missing/../bin"),
        Err(Error::NotFound)
    ));
    assert!(matches!(files.read("/bin"), Err(Error::IsDirectory)));
}
#[test]
fn supplied_keys_are_validated_and_inferred_directory_collisions_rejected() {
    for path in [
        "", "/", "relative", "/a/", "/a//b", "/a/./b", "/a/../b", "/a\0b",
    ] {
        assert!(
            Files::new(BTreeMap::from([(path.into(), Arc::from([]))])).is_err(),
            "{path}"
        );
    }
    let long = format!("/{}", "a".repeat(PATH_MAX - 1));
    assert!(matches!(
        Files::new(BTreeMap::from([(long, Arc::from([]))])),
        Err(Error::TooLong)
    ));
    assert!(matches!(
        Files::new(BTreeMap::from([
            ("/a".into(), Arc::from([])),
            ("/a/b".into(), Arc::from([]))
        ])),
        Err(Error::Exists)
    ));
}
#[test]
fn namespace_clones_share_payload_and_new_images_do_not_change_old_namespace() {
    let original = files();
    let cloned = original.clone();
    assert!(Arc::ptr_eq(
        &original.read("/bin/prog").unwrap(),
        &cloned.read("/bin/prog").unwrap()
    ));
    let extended = original
        .with_file("/new/image".into(), Arc::from(&b"new"[..]))
        .unwrap();
    assert!(matches!(original.read("/new/image"), Err(Error::NotFound)));
    assert_eq!(&*extended.read("/new/image").unwrap(), b"new");
    assert!(matches!(
        original.with_file("/bin/prog".into(), Arc::from([])),
        Err(Error::Exists)
    ));
    assert!(matches!(
        original.with_file("/bin".into(), Arc::from([])),
        Err(Error::Exists)
    ));
}
#[test]
fn utf8_component_and_total_path_byte_limits_are_exact() {
    let name = format!("{}a", "é".repeat(127));
    assert_eq!(name.len(), NAME_MAX);
    let path = format!("/{name}");
    let namespace = Files::new(BTreeMap::from([(path.clone(), Arc::from([]))])).unwrap();
    assert!(namespace.lookup(&path).is_ok());
    assert!(matches!(
        namespace.lookup(&format!("/{}", "é".repeat(128))),
        Err(Error::TooLong)
    ));
    let path = format!(
        "/{}/{}",
        vec!["a".repeat(255); 15].join("/"),
        "b".repeat(254)
    );
    assert_eq!(path.len(), PATH_MAX - 1);
    let namespace = Files::new(BTreeMap::from([(path.clone(), Arc::from([]))])).unwrap();
    assert!(namespace.lookup(&path).is_ok());
    assert!(matches!(
        namespace.lookup(&format!("{path}b")),
        Err(Error::TooLong)
    ));
    assert!(matches!(
        Files::new(BTreeMap::from([(format!("{path}b"), Arc::from([]))])),
        Err(Error::TooLong)
    ));
}
