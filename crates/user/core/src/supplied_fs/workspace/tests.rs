use super::*;

#[test]
fn hard_link_names_consume_entry_quota_and_share_data_until_last_close() {
    let workspace = Workspace::new(WorkspaceFlavor::Linux);
    let root = &workspace.root;
    let owner = (101, 102);
    let (original, _) = workspace
        .create("source".into(), 0o600, owner, true, root)
        .unwrap();
    original.write(None, b"data").unwrap();
    let source = Node::File(original.clone());
    assert_eq!(
        workspace.link(&source, root, "blocked".into(), (103, 102), &[]),
        Err(Error::PermissionDenied)
    );
    workspace
        .link(&source, root, "alias".into(), owner, &[])
        .unwrap();
    let Node::File(alias) = workspace.get(&workspace.root, "alias").unwrap().unwrap() else {
        panic!("expected a file hard link");
    };
    assert_eq!(original.ino(), alias.ino());
    assert_eq!(original.link_count(), 2);
    assert_eq!(
        workspace.capacity().unwrap().nodes_available,
        MAX_NODES as u64 - 2
    );
    assert_eq!(
        workspace.capacity().unwrap().bytes_available,
        MAX_BYTES as u64 - 4
    );
    workspace.unlink("source", owner.0, root).unwrap();
    alias.write(None, b"!").unwrap();
    assert_eq!(original.snapshot().unwrap().as_ref(), b"data!");
    assert_eq!(original.link_count(), 1);
    drop(source);
    drop(original);
    workspace.unlink("alias", owner.0, root).unwrap();
    assert_eq!(alias.link_count(), 0);
    assert_eq!(
        workspace.link(
            &Node::File(alias.clone()),
            root,
            "revived".into(),
            owner,
            &[]
        ),
        Err(Error::NotFound)
    );
    assert_eq!(
        workspace.capacity().unwrap().bytes_available,
        MAX_BYTES as u64 - 5
    );
    drop(alias);
    assert_eq!(
        workspace.capacity().unwrap().nodes_available,
        MAX_NODES as u64
    );
    assert_eq!(
        workspace.capacity().unwrap().bytes_available,
        MAX_BYTES as u64
    );
}

#[test]
fn clone_reserves_quota_atomically_and_detaches_contents_on_write() {
    let workspace = Workspace::new(WorkspaceFlavor::Darwin);
    let root = &workspace.root;
    let owner = (101, 102);
    let (source, _) = workspace
        .create("source".into(), 0o600, owner, true, root)
        .unwrap();
    let node = Node::File(source.clone());
    let source_len = (3 * MAX_BYTES / 4) as u64;
    source.resize(source_len).unwrap();
    let before = workspace.capacity().unwrap();
    assert_eq!(
        workspace.clone_leaf(&node, root, "copy".into(), owner, false, false),
        Err(Error::NoSpace)
    );
    assert!(workspace.get(&workspace.root, "copy").unwrap().is_none());
    let after = workspace.capacity().unwrap();
    assert_eq!(after.bytes_available, before.bytes_available);
    assert_eq!(after.nodes_available, before.nodes_available);

    source.resize(4).unwrap();
    source.write(Some(0), b"data").unwrap();
    workspace
        .clone_leaf(&node, root, "copy".into(), owner, false, false)
        .unwrap();
    let Node::File(copy) = workspace.get(&workspace.root, "copy").unwrap().unwrap() else {
        panic!("expected a file clone");
    };
    assert_ne!(source.ino(), copy.ino());
    assert!(Arc::ptr_eq(
        &source.inode.contents.lock().unwrap().snapshot().unwrap(),
        &copy.inode.contents.lock().unwrap().snapshot().unwrap()
    ));
    source.write(Some(0), b"next").unwrap();
    assert_eq!(copy.snapshot().unwrap().as_ref(), b"data");
    assert_eq!(
        workspace.capacity().unwrap().bytes_available,
        MAX_BYTES as u64 - 8
    );
    source.resize(0).unwrap();
    assert_eq!(copy.snapshot().unwrap().as_ref(), b"data");
    assert_eq!(
        workspace.capacity().unwrap().bytes_available,
        MAX_BYTES as u64 - 4
    );
}

#[test]
fn removed_storage_survives_recreation_until_the_last_descriptor_closes() {
    let files = Workspace::new(WorkspaceFlavor::Linux);
    let name = "value";
    let (before, created) = files
        .create(name.into(), 0o600, (101, 102), true, &files.root)
        .unwrap();
    assert!(created);
    assert!(matches!(
        files.create(name.into(), 0o600, (103, 104), true, &files.root),
        Err(Error::Exists)
    ));
    let (existing, created) = files
        .create(name.into(), 0, (103, 104), false, &files.root)
        .unwrap();
    assert!(!created);
    assert!(Arc::ptr_eq(&existing, &before));
    drop(existing);
    assert_eq!(before.mode(), 0o600);
    assert_eq!(before.write(Some(2), b"first").unwrap(), 7);
    assert_eq!(before.write(None, b"!").unwrap(), 8);
    assert_eq!(before.snapshot().unwrap().as_ref(), b"\0\0first!");
    assert_eq!(before.ownership(), (101, 102));
    assert!(before.permits(6, (101, 102), &[]));
    assert!(!before.permits(4, (103, 102), &[]));
    assert!(!before.permits(1, (0, 0), &[]));
    assert!(matches!(
        files.unlink(name, 103, &files.root),
        Err(Error::PermissionDenied)
    ));
    files.unlink(name, 101, &files.root).unwrap();
    assert_eq!(before.link_count(), 0);
    assert!(files.get(&files.root, name).unwrap().is_none());
    let (after, _) = files
        .create(name.into(), 0o640, (103, 104), true, &files.root)
        .unwrap();
    assert_eq!(after.link_count(), 1);
    assert!(after.permits(4, (101, 102), &[104]));
    assert_ne!(before.ino(), after.ino());
    assert_eq!(after.len(), 0);
    assert_eq!(before.len(), 8);
    assert_eq!(files.children(&files.root).unwrap(), [name]);
    assert!(matches!(
        after.resize(MAX_BYTES as u64),
        Err(Error::NoSpace)
    ));
    drop(before);
    after.resize(MAX_BYTES as u64).unwrap();
    assert_eq!(after.len(), MAX_BYTES as u64);
    after.resize(3).unwrap();
    assert_eq!(after.snapshot().unwrap().as_ref(), b"\0\0\0");
    assert!(matches!(
        after.write(Some(u64::MAX), b"x"),
        Err(Error::TooLarge)
    ));
    assert_eq!(after.len(), 3);
}
